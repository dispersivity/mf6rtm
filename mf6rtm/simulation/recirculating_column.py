"""Reservoir of a recirculating column experiment, kept by mf6rtm.

Water leaving the column at the outlet goes into a well-mixed reservoir and is
injected again at the inlet well. MODFLOW 6 only sees the outlet boundary and the
inlet well; mf6rtm keeps the reservoir's volume and water composition.

Experimental, and meant for recirculating column experiments only.

Conventions
-----------
* Volumes are in m3, concentrations in mol/m3, flows in m3 per model time unit.
* Flows are positive numbers: ``flow_from_column`` enters the reservoir,
  ``flow_to_column`` leaves it.
* The reservoir volume follows the two flows. Nothing else adds or removes water.
* :class:`ReservoirChemistry` works in PhreeqcRM units (mol/L, no charge offset).
* Output: ``sout_recirculating_column.csv`` (selected output of the reservoir and the
  total moles left of each kinetic reactant, one row per reacting step) and ``recirculating_column_budget.csv`` (moles per step and component).
"""

from __future__ import annotations

import csv
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import phreeqcrm
import yaml

from mf6rtm import utils

if TYPE_CHECKING:  # pragma: no cover
    from mf6rtm.simulation.solver import Mf6RTM

# writing the inlet through AUXVAR_IDM was checked on 6.7.0 and 6.9.0.dev0, not on older versions
_MIN_MODFLOW = (6, 7, 0)
_OUTLET_TYPES = ("CHD", "GHB", "DRN", "WEL")

# what Mup3d asks PhreeqcRM to report when the PHREEQC input has no SELECTED_OUTPUT of its own
_DEFAULT_OUTPUT_VARS = (("SolutionProperties", "true"), ("SolutionTotalMolalities", "true"))
SOUT_FILE = "sout_recirculating_column.csv"
BUDGET_FILE = "recirculating_column_budget.csv"
# mol/m3; smaller values below zero are rounding
_NEGATIVE_TOLERANCE = 1.0e-9
_BUDGET_COLUMNS = ("from_column", "to_column", "reaction", "stored")


def mix(
    volume: float,
    conc: np.ndarray,
    flow_from_column: float,
    conc_from_column: np.ndarray,
    flow_to_column: float,
    conc_to_column: np.ndarray,
    dt: float,
    where: str = "",
) -> tuple[float, np.ndarray]:
    """Mix one time step of column outflow into the reservoir.

    Parameters
    ----------
    volume : float
        Reservoir volume before the step.
    conc : ndarray
        Reservoir concentrations before the step, one per component.
    flow_from_column : float
        Flow leaving the column at the outlet during the step.
    conc_from_column : ndarray
        Concentrations of that water.
    flow_to_column : float
        Flow injected at the inlet during the step.
    conc_to_column : ndarray
        Concentrations MODFLOW 6 injected during the step.
    dt : float
        Length of the step.
    where : str, optional
        Step label for the error message, for example ``"step 12 (period 1)"``.

    Returns
    -------
    volume : float
        Reservoir volume after the step.
    conc : ndarray
        Reservoir concentrations after the step, before any reaction.

    Raises
    ------
    ValueError
        If the step injects more water than the reservoir holds, or leaves it empty.
    """
    taken = flow_to_column * dt
    new_volume = volume + flow_from_column * dt - taken
    if taken > volume or new_volume <= 0.0:
        at = f" at {where}" if where else ""
        raise ValueError(
            f"Recirculating column reservoir would run empty{at}: the inlet takes "
            f"{taken:.4g} m3 and the reservoir holds {volume:.4g} m3. Use steps of "
            f"{volume / flow_to_column:.4g} or shorter, or a larger reservoir."
        )
    moles = (
        volume * np.asarray(conc, dtype=float)
        + flow_from_column * dt * np.asarray(conc_from_column, dtype=float)
        - taken * np.asarray(conc_to_column, dtype=float)
    )
    return new_volume, moles / new_volume


def budget(
    volume: float,
    conc_mixed: np.ndarray,
    conc_reacted: np.ndarray,
    flow_from_column: float,
    conc_from_column: np.ndarray,
    flow_to_column: float,
    conc_to_column: np.ndarray,
    dt: float,
) -> dict:
    """Mass budget of the reservoir for one time step, in moles per component.

    Parameters
    ----------
    volume : float
        Reservoir volume after the step, as returned by :func:`mix`.
    conc_mixed : ndarray
        Concentrations after mixing, as returned by :func:`mix`.
    conc_reacted : ndarray
        Concentrations after the reservoir reaction (``conc_mixed`` if none).
    flow_from_column, conc_from_column, flow_to_column, conc_to_column, dt
        As given to :func:`mix`.

    Returns
    -------
    dict
        ``volume`` (float) and, as arrays with one value per component,
        ``from_column``, ``to_column``, ``reaction`` (positive when the reaction
        adds mass to the water) and ``stored`` (at the end of the step).
    """
    conc_mixed = np.asarray(conc_mixed, dtype=float)
    conc_reacted = np.asarray(conc_reacted, dtype=float)
    return {
        "volume": volume,
        "from_column": flow_from_column * dt * np.asarray(conc_from_column, dtype=float),
        "to_column": flow_to_column * dt * np.asarray(conc_to_column, dtype=float),
        "reaction": volume * (conc_reacted - conc_mixed),
        "stored": volume * conc_reacted,
    }


def _read_kinetics_m0(phinp: str | Path, number: int) -> dict:
    """Names and starting moles of the rates in one KINETICS block of a PHREEQC input."""
    m0, name, inside = {}, None, False
    for line in Path(phinp).read_text().splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if not inside:
            inside = [w.upper() for w in words[:2]] == ["KINETICS", str(number)]
        elif words[0].upper() == "END":
            break
        elif words[0] == "-m0":
            m0[name] = float(words[1])
        elif not words[0].startswith("-"):
            name = words[0]
            m0[name] = 1.0  # PHREEQC's default
    if not m0:
        raise ValueError(f"Recirculating column: no KINETICS {number} block with rates in {phinp}.")
    return m0


class ReservoirChemistry:
    """One-cell PhreeqcRM holding the reservoir water.

    It is built from the same database and PHREEQC input as the grid cells, so
    it carries the same components in the same order.

    Parameters
    ----------
    database : str or Path
        PHREEQC database.
    phinp : str or Path
        PHREEQC input holding the start solution and the reservoir's phases.
    solution : int
        Number of the SOLUTION the reservoir starts with. It is used as typed:
        the phases are first met in :meth:`react`.
    phases_block : int, optional
        Number of the EQUILIBRIUM_PHASES block of the reservoir. Without it the
        reservoir only speciates.
    componenth2o : bool, optional
        Whether water is its own component, as set for the grid cells.
    output_vars : list of tuple, optional
        ``(option, definition)`` pairs of PhreeqcRM's ``AddOutputVars``, as
        written in the grid's ``mf6rtm.yaml``, so that the reservoir reports
        what the grid cells report. Default is the solution properties and
        total molalities.
    kinetics_block : int, optional
        Number of the KINETICS block of the reservoir, with moles per litre of
        water at the start volume. Its moles carry over from one :meth:`react`
        to the next; the phases are refilled instead.
    volume : float, optional
        Start volume in m3; needed with ``kinetics_block``. A rate reads the
        current volume as ``CALC_VALUE("reservoir_volume")``.

    Attributes
    ----------
    components : list of str
        Component names, in PhreeqcRM order.

    Raises
    ------
    FileNotFoundError
        If the database or the PHREEQC input is missing.
    ValueError
        If ``kinetics_block`` comes without a volume or is not in the input.
    """

    def __init__(
        self,
        database: str | Path,
        phinp: str | Path,
        solution: int,
        phases_block: int | None = None,
        componenth2o: bool = False,
        output_vars: list[tuple[str, str]] | None = None,
        kinetics_block: int | None = None,
        volume: float | None = None,
    ) -> None:
        for path in (database, phinp):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Recirculating column: file not found: {path}")
        self.solution = solution
        self.phases_block = phases_block
        self._m0 = {}
        if kinetics_block is not None:
            if volume is None:
                raise ValueError("Recirculating column: a reservoir with rates needs its start volume.")
            self._m0 = _read_kinetics_m0(phinp, kinetics_block)
        # moles per litre of reservoir water: the PHREEQC cell always holds 1 L
        self._moles = dict(self._m0)
        self._volume = volume
        # built from a PhreeqcRM YAML, as the grid cells are: the output switches only exist there
        setup = phreeqcrm.YAMLPhreeqcRM()
        setup.YAMLSetGridCellCount(1)
        setup.YAMLThreadCount(1)
        setup.YAMLSetComponentH2O(componenth2o)
        setup.YAMLUseSolutionDensityVolume(False)
        setup.YAMLSetUnitsSolution(2)  # mol/L
        setup.YAMLSetUnitsPPassemblage(1)  # mol/L of water
        setup.YAMLSetUnitsKinetics(1)  # mol/L of water
        setup.YAMLSetPorosity([1.0])
        setup.YAMLSetRepresentativeVolume([1.0])
        setup.YAMLLoadDatabase(str(Path(database).resolve()))
        setup.YAMLRunFile(True, True, True, str(Path(phinp).resolve()))
        setup.YAMLRunString(True, False, True, "DELETE; -all")
        for option, definition in (_DEFAULT_OUTPUT_VARS if output_vars is None else output_vars):
            setup.YAMLAddOutputVars(option, definition)
        setup.YAMLFindComponents()
        rm = phreeqcrm.BMIPhreeqcRM()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "reservoir.yaml")
            setup.WriteYAMLDoc(path)
            rm.initialize(path)
        rm.SetScreenOn(False)
        self.rm = rm
        self.components = [str(c) for c in rm.GetComponents()]
        self._reset(with_phases=False)
        self._start = np.array(rm.GetConcentrations(), dtype=float)
        # PhreeqcRM only knows its output columns after a first run
        rm.SetSelectedOutputOn(True)
        utils.check_phreeqcrm_status(rm, rm.RunCells(), "RunCells")
        rm.SetCurrentSelectedOutputUserNumber(rm.GetNthSelectedOutputUserNumber(0))
        self._columns = [str(h) for h in rm.GetSelectedOutputHeadings()]
        if kinetics_block is not None:
            self._add_kinetics(kinetics_block)

    def _add_kinetics(self, number: int) -> None:
        """Put the rates in the cell and report their moles in an output block of their own."""
        self._reset(kinetics_block=number)
        blocks = [self.rm.GetNthSelectedOutputUserNumber(i) for i in range(self.rm.GetSelectedOutputCount())]
        self._output_block = blocks[0]
        # numbered last, so that the first block stays the one that is reported
        self._moles_block = max(blocks) + 1
        headings = " ".join(f"m{i}" for i in range(len(self._m0)))
        moles = ", ".join(f'KIN("{name}")' for name in self._m0)
        self._run_string(f"SELECTED_OUTPUT {self._moles_block}\n-reset false\n"
                         f"USER_PUNCH {self._moles_block}\n-headings {headings}\n10 PUNCH {moles}\nEND\n")
        self._write_volume()

    def _run_string(self, text: str) -> None:
        """Run PHREEQC input in the reservoir cell."""
        utils.check_phreeqcrm_status(self.rm, self.rm.RunString(True, False, False, text), "RunString")

    def _write_volume(self) -> None:
        """Give the rates the current reservoir volume."""
        self._run_string(utils.reservoir_volume_block(self._volume))

    def _change_volume(self, volume: float) -> None:
        """Rescale the moles per litre, so the total does not change when the reservoir gains or loses water."""
        factor = self._volume / volume
        self._volume = volume
        self._moles = {name: float(m * factor) for name, m in self._moles.items()}
        self._m0 = {name: float(m * factor) for name, m in self._m0.items()}
        text = "KINETICS_MODIFY 0\n"
        for name, m in self._moles.items():
            text += f"-component {name}\n-m {m!r}\n-m0 {self._m0[name]!r}\n"
        self._run_string(text + "END\n")
        self._write_volume()

    def _read_moles(self) -> None:
        """Read what is left of each kinetic reactant after a reaction."""
        self.rm.SetCurrentSelectedOutputUserNumber(self._moles_block)
        self._moles = dict(zip(self._m0, (float(m) for m in self.rm.GetSelectedOutput())))
        self.rm.SetCurrentSelectedOutputUserNumber(self._output_block)

    def _reset(self, with_phases: bool = True, kinetics_block: int = -1) -> None:
        """Put back the start solution and full phase amounts.

        Kinetic moles carry over, unless ``kinetics_block`` puts a block in.
        """
        ic1 = [-1] * 7
        ic1[0] = self.solution
        ic1[6] = kinetics_block
        if with_phases and self.phases_block is not None:
            ic1[1] = self.phases_block
        status = self.rm.InitialPhreeqc2Module(ic1)
        utils.check_phreeqcrm_status(self.rm, status, "InitialPhreeqc2Module")

    def start_concentrations(self) -> np.ndarray:
        """Component concentrations of the start solution, in mol/L."""
        return self._start.copy()

    def kinetic_moles(self) -> dict:
        """Total moles of each kinetic reactant in the reservoir, by rate name."""
        return {name: m * utils.concentration_l_to_m3(self._volume) for name, m in self._moles.items()}

    def react(self, conc: np.ndarray, where: str = "", dt: float = 0.0, volume: float | None = None,
              time: float | None = None) -> np.ndarray:
        """Bring the water to equilibrium with the reservoir's phases and run its rates.

        Parameters
        ----------
        conc : ndarray
            Component concentrations of the mixed water, in mol/L.
        where : str, optional
            Step label for the error message, for example ``"step 12 (period 1)"``.
        dt : float, optional
            Time the rates run over, in seconds. Without rates it plays no part.
        volume : float, optional
            Reservoir volume now, in m3. Default is the volume of the last call.
            Without rates it plays no part.
        time : float, optional
            Run time at the end of ``dt``, in seconds. A rate reads it as
            ``TOTAL_TIME``, which runs from ``time - dt`` to ``time``. Default
            is ``dt``, as if the run starts here.

        Returns
        -------
        ndarray
            Component concentrations after the reaction, in mol/L.

        Raises
        ------
        RuntimeError
            If PHREEQC fails on the reservoir water.
        """
        # every step starts with full phase amounts, so the air never runs out
        self._reset()
        if self._m0 and volume is not None and volume != self._volume:
            self._change_volume(volume)
        self.rm.SetConcentrations(list(np.asarray(conc, dtype=float)))
        self.rm.SetTime(float(dt if time is None else time))
        self.rm.SetTimeStep(float(dt) if self._m0 else 0.0)  # equilibrium alone takes no time
        self.rm.SetSelectedOutputOn(True)
        status = self.rm.RunCells()
        if status is not None and status < 0:
            at = f" at {where}" if where else ""
            raise RuntimeError(f"Recirculating column reservoir did not converge{at}.\n{self.rm.GetErrorString()}")
        if self._m0:
            self._read_moles()
        return np.array(self.rm.GetConcentrations(), dtype=float)

    def output_columns(self) -> list[str]:
        """Column names of the selected output.

        As for the grid cells, the lowest-numbered SELECTED_OUTPUT block is read.
        """
        return list(self._columns)

    def selected_output(self) -> dict:
        """Selected output of the reservoir after the last :meth:`react`, by column name."""
        return dict(zip(self._columns, (float(v) for v in self.rm.GetSelectedOutput())))


class RecirculatingColumn:
    """The reservoir of a recirculating column, hooked into the run loop.

    Each time step: :meth:`start_step` writes the reservoir water to the inlet
    well, :meth:`read_step` reads what left the column and what was injected,
    and :meth:`end_step` mixes the reservoir and, on the steps where the grid
    cells react, reacts it.

    Parameters
    ----------
    mf6rtm : Mf6RTM
        The reactive transport instance (MODFLOW 6 API, grid PhreeqcRM, settings).
    settings : dict
        The ``recirculating_column`` section of ``mf6rtm.toml``: ``inlet``,
        ``outlet``, ``volume``, ``solution`` and, optionally, ``phases_block``,
        ``kinetics_block`` and ``substeps``.

    Attributes
    ----------
    volume : float
        Reservoir volume, in m3.
    conc : ndarray
        Reservoir concentrations as MODFLOW 6 holds them: mol/m3, with the charge
        offset, in the component order of the grid PhreeqcRM.
    last_budget : dict
        Mass budget of the last time step, see :func:`budget`.
    """

    def __init__(self, mf6rtm: Mf6RTM, settings: dict) -> None:
        self.mf6rtm = mf6rtm
        self.inlet = str(settings["inlet"])
        self.outlet = str(settings["outlet"])
        self.volume = float(settings["volume"])
        self.solution = int(settings["solution"])
        self.phases_block = settings.get("phases_block")
        self.kinetics_block = settings.get("kinetics_block")
        self.substeps = int(settings.get("substeps", 1))
        self.chemistry = None
        self.conc = None
        self.last_budget = None
        self._columns = None
        self._charge = None
        self._step = None

    # ------------------------------------------------------------------ prepare
    def prepare(self) -> None:
        """Check the flow packages, build the reservoir chemistry and set the starting water."""
        if self.substeps < 1:
            raise ValueError(f"Recirculating column substeps must be a whole number of 1 or more, got {self.substeps}.")
        timing = self.mf6rtm.config.reactive["timing"]
        if self.substeps > 1 and timing != "all":
            raise ValueError("Recirculating column substeps above 1 needs reactions at every time step; "
                             f"set the reactive timing to 'all' (now '{timing}') or substeps to 1.")
        version = str(self.mf6rtm.mf6api.get_version())
        numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
        if numbers is None or tuple(int(n) for n in numbers.groups()) < _MIN_MODFLOW:
            lowest = ".".join(str(n) for n in _MIN_MODFLOW)
            raise RuntimeError(f"Recirculating column needs MODFLOW 6 {lowest} or later, found {version}.")
        sim = self.mf6rtm.mf6api.sim
        gwf = next(name for name in sim.model_names if sim.get_model(name).model_type == "gwf6")
        self._inlet_address = f"{gwf.upper()}/{self.inlet.upper()}"
        self._outlet_address = f"{gwf.upper()}/{self.outlet.upper()}"
        inlet_type = self._package_type(self._inlet_address, "inlet", self.inlet)
        outlet_type = self._package_type(self._outlet_address, "outlet", self.outlet)
        if inlet_type != "WEL":
            raise ValueError(f"Recirculating column inlet '{self.inlet}' is a {inlet_type} package; "
                             "the inlet must be a WEL package.")
        if outlet_type not in _OUTLET_TYPES:
            raise ValueError(f"Recirculating column outlet '{self.outlet}' is a {outlet_type} package; "
                             "the outlet must be CHD, GHB, DRN or WEL.")

        self.components = [str(c) for c in self.mf6rtm.phreeqcbmi.components]
        lowered = [c.lower() for c in self.components]
        self._charge = lowered.index("charge") if "charge" in lowered else None
        self._columns = self._inlet_columns()
        self.chemistry = self._build_chemistry()
        if [str(c) for c in self.chemistry.components] != self.components:
            raise ValueError(f"Recirculating column: reservoir and grid components differ: "
                             f"{list(self.chemistry.components)} != {self.components}")
        self.conc = self._from_phreeqcrm(self.chemistry.start_concentrations())
        self._start_files()
        self._check_charge("reservoir", self.conc)
        if self._charge is not None:
            model = self.mf6rtm.component_model_dict[self.components[self._charge]].upper()
            self._check_charge("column", self.mf6rtm.mf6api.get_value(f"{model}/X"), component=False)

    def _check_charge(self, what: str, values, where: str = "", component: bool = True) -> None:
        """Stop when the charge MODFLOW 6 carries is not positive.

        MODFLOW 6 takes no solute out at an outlet where the concentration is
        negative. In a closed loop a negative charge comes back and grows.
        """
        if self._charge is None:
            return
        lowest = float(np.min(np.asarray(values, dtype=float)[self._charge] if component else values))
        if not lowest > 0.0:
            at = f" at {where}" if where else ""
            raise ValueError(
                f"Recirculating column: the charge of the {what} is not positive ({lowest:.4g} mol/m3){at}. "
                "MODFLOW 6 takes no solute out at an outlet where the concentration is negative, so in a "
                "closed loop a negative charge grows. Set a charge offset that keeps it positive: "
                "model.set_charge_offset(value) at setup and charge_offset=value at run."
            )

    def _package_type(self, address: str, role: str, name: str) -> str:
        """MODFLOW 6 type of a flow package, for example ``"WEL"``."""
        try:
            return str(self.mf6rtm.mf6api.get_value(f"{address}/PACKAGE_TYPE")[0]).strip().upper()
        except Exception:  # the API raises its own error type for an unknown address
            raise ValueError(f"Recirculating column {role} '{name}' not found in the running flow model.") from None

    def _inlet_columns(self) -> list[int]:
        """Column of each component in the inlet's concentration columns, matched by name."""
        names = [str(n).strip().upper() for n in self.mf6rtm.mf6api.get_value(f"{self._inlet_address}/AUXNAME_CST")]
        missing = [c for c in self.components if c.upper() not in names]
        if missing:
            raise ValueError(f"Recirculating column inlet '{self.inlet}' has no concentration column for {missing}; "
                             f"its columns are {names}. Give the inlet a ChemStress with solution {self.solution}.")
        return [names.index(c.upper()) for c in self.components]

    def _build_chemistry(self) -> ReservoirChemistry:
        """Reservoir PhreeqcRM from the database and PHREEQC input of the run folder."""
        wd = Path(self.mf6rtm.wd)
        database = Path(self.mf6rtm.phreeqcbmi.GetDatabaseFileName())
        if not database.is_absolute():
            database = wd / database
        return ReservoirChemistry(database, wd / "phinp.dat", self.solution, self.phases_block,
                                  componenth2o="H2O" in self.components, output_vars=self._grid_output_vars(),
                                  kinetics_block=self.kinetics_block, volume=self.volume)

    def _grid_output_vars(self) -> list[tuple[str, str]] | None:
        """The output switches of the grid cells, from the run folder's ``mf6rtm.yaml``."""
        path = Path(self.mf6rtm.wd) / "mf6rtm.yaml"
        if not path.is_file():
            return None
        with open(path) as file:
            entries = yaml.safe_load(file) or []
        return [(str(e["option"]), str(e["definition"])) for e in entries
                if isinstance(e, dict) and e.get("key") == "AddOutputVars"] or None

    # ------------------------------------------------------------------ output files
    def _start_files(self) -> None:
        """Write the headers of the two output files, replacing files of an earlier run."""
        wd = Path(self.mf6rtm.wd)
        self._sout_columns = list(self.chemistry.output_columns())
        has_time = any("time" in c.lower() for c in self._sout_columns)
        moles = [f"kinetic_moles_{name}" for name in self.chemistry.kinetic_moles()]
        with open(wd / SOUT_FILE, "w", newline="") as file:
            csv.writer(file).writerow(([] if has_time else ["time_d"]) + self._sout_columns + moles)
        with open(wd / BUDGET_FILE, "w", newline="") as file:
            csv.writer(file).writerow(["time_d", "component", "volume", *_BUDGET_COLUMNS])

    def _write_step(self, time: float, reacted: bool) -> None:
        """Append the step to the budget file and, when the reservoir reacted, to the output file."""
        wd = Path(self.mf6rtm.wd)
        row = self.last_budget
        with open(wd / BUDGET_FILE, "a", newline="") as file:
            writer = csv.writer(file)
            for i, component in enumerate(self.components):
                writer.writerow([time, component, row["volume"], *(row[key][i] for key in _BUDGET_COLUMNS)])
        if reacted:
            output = self.chemistry.selected_output()
            has_time = any("time" in c.lower() for c in self._sout_columns)
            values = [time if "time" in c.lower() else output[c] for c in self._sout_columns]
            values += self.chemistry.kinetic_moles().values()
            with open(wd / SOUT_FILE, "a", newline="") as file:
                csv.writer(file).writerow(values if has_time else [time, *values])

    # ------------------------------------------------------------------ units
    def _offset(self) -> np.ndarray:
        """Charge offset per component: mf6rtm adds it to the charge MODFLOW 6 carries."""
        return np.array([self.mf6rtm.charge_offset if c.lower() == "charge" else 0.0 for c in self.components])

    def _from_phreeqcrm(self, conc: np.ndarray) -> np.ndarray:
        return utils.concentration_l_to_m3(np.asarray(conc, dtype=float)) + self._offset()

    def _to_phreeqcrm(self, conc: np.ndarray) -> np.ndarray:
        return utils.concentration_m3_to_l(np.asarray(conc, dtype=float) - self._offset())

    def _where(self) -> str:
        return f"step {self.mf6rtm.mf6api.kstp} (period {self.mf6rtm.mf6api.kper})"

    # ------------------------------------------------------------------ time step
    def start_step(self) -> None:
        """Write the reservoir water to the inlet well.

        Call it right after ``prepare_time_step``: MODFLOW 6 puts the input-file
        values back there at each stress period that lists the well.
        """
        address = f"{self._inlet_address}/AUXVAR_IDM"
        aux = np.array(self.mf6rtm.mf6api.get_value(address), dtype=float)
        aux[0, self._columns] = self.conc
        self.mf6rtm.mf6api.set_value(address, aux)

    def read_step(self, dt: float) -> None:
        """Read what left the column and what was injected in this step.

        Call it after transport is solved and before the grid reactions are
        written back: MODFLOW 6 takes the outlet water out at the concentration
        transport gave it.
        """
        mf6api = self.mf6rtm.mf6api
        where = self._where()
        wells = int(mf6api.get_value(f"{self._inlet_address}/NBOUND")[0])
        if wells != 1:
            raise ValueError(f"Recirculating column inlet '{self.inlet}' has {wells} wells at {where}; "
                             "one inlet well is supported.")
        flow_to_column = float(mf6api.get_value(f"{self._inlet_address}/SIMVALS")[0])
        if not flow_to_column > 0.0:
            raise ValueError(f"Recirculating column inlet '{self.inlet}' does not inject at {where} "
                             f"(rate {flow_to_column:.4g}).")
        conc_to_column = np.array(mf6api.get_value(f"{self._inlet_address}/AUXVAR_IDM"), dtype=float)[0, self._columns]

        cells = int(mf6api.get_value(f"{self._outlet_address}/NBOUND")[0])
        flows = np.array(mf6api.get_value(f"{self._outlet_address}/SIMVALS"), dtype=float)[:cells]
        if (flows > 0.0).any():
            raise ValueError(f"Recirculating column outlet '{self.outlet}' has inflow at {where}; "
                             "all its cells must take water out.")
        nodes = np.array(mf6api.get_value(f"{self._outlet_address}/NODELIST"), dtype=int)[:cells] - 1
        flow_from_column = float(-flows.sum())
        conc_from_column = np.zeros(len(self.components))
        if flow_from_column > 0.0:
            weights = -flows / flow_from_column
            for i, component in enumerate(self.components):
                model = self.mf6rtm.component_model_dict[component].upper()
                conc_from_column[i] = float(np.sum(weights * np.asarray(mf6api.get_value(f"{model}/X"))[nodes]))
            self._check_charge("outlet water", conc_from_column, where=where)
        self._step = (flow_from_column, conc_from_column, flow_to_column, conc_to_column, dt, where)

    def end_step(self, react: bool = True, dt_react: float = 0.0) -> None:
        """Mix the step into the reservoir and react it. Call it before ``finalize_time_step``.

        With ``substeps`` above 1 the step is split into equal parts. Each part
        mixes its share of the water and then reacts for its share of the time.

        Parameters
        ----------
        react : bool, optional
            Whether the grid cells react in this step. When they do not, the
            reservoir only mixes and PHREEQC is not called.
        dt_react : float, optional
            Time since the last reaction step, in model time units: how long the
            reservoir's rates run.
        """
        flow_from_column, conc_from_column, flow_to_column, conc_to_column, dt, where = self._step
        ctime = float(self.mf6rtm.ctime)  # still the start of this step
        offset = self._offset()
        # the whole step at once: stops when the step takes more water than the reservoir holds
        _, whole = mix(self.volume, self.conc, flow_from_column, conc_from_column,
                       flow_to_column, conc_to_column, dt, where=where)
        lowest = np.minimum(np.minimum(self.conc, whole), 0.0) - _NEGATIVE_TOLERANCE

        parts = self.substeps if react else 1
        volume, reacted, reaction = self.volume, self.conc, 0.0
        for part in range(1, parts + 1):
            at = where if parts == 1 else f"{where}, part {part} of {parts}"
            volume, mixed = mix(volume, reacted, flow_from_column, conc_from_column,
                                flow_to_column, conc_to_column, dt / parts, where=at)
            if parts > 1:
                self._check_negative(mixed, lowest, at)
            reacted = mixed
            if react:
                seconds = dt_react / parts / self.mf6rtm.time_conversion
                end = (ctime + dt * part / parts) / self.mf6rtm.time_conversion
                reacted = self._from_phreeqcrm(
                    self.chemistry.react(self._to_phreeqcrm(mixed), where=at, dt=seconds, volume=volume, time=end))
            self._check_charge("reservoir", reacted, where=at)
            # the budget holds the real charge, without the offset MODFLOW 6 carries
            row = budget(volume, mixed - offset, reacted - offset, flow_from_column,
                         conc_from_column - offset, flow_to_column, conc_to_column - offset, dt)
            reaction = reaction + row["reaction"]
        self.last_budget = {**row, "reaction": reaction}
        self.volume, self.conc = volume, reacted
        self._write_step(ctime + dt, reacted=react)

    def _check_negative(self, mixed: np.ndarray, lowest: np.ndarray, where: str) -> None:
        """Stop when a part of the step takes out more of a component than a rate has left.

        The column took its water at the concentration from the start of the
        step, so every part gives the same amount, however fast the rate is.
        Values that are negative without the split are let through, as is the charge.
        """
        for i, component in enumerate(self.components):
            if i != self._charge and mixed[i] < lowest[i]:
                raise ValueError(
                    f"Recirculating column: {component} in the reservoir would go below zero ({mixed[i]:.4g} mol/m3) "
                    f"at {where}. The reservoir uses it up faster than the step allows for the water the column "
                    "has already taken. Use shorter MODFLOW 6 time steps."
                )
