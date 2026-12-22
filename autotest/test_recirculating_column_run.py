"""Recirculating column: real runs on a small 1D column (MODFLOW 6 + PhreeqcRM)."""
import platform
import sys
import warnings
from pathlib import Path

import flopy
import numpy as np
import pandas as pd
import pytest

from mf6rtm.mup3d.base import ChemStress, Mup3d, Solutions, working_dir
from mf6rtm.simulation.recirculating_column import ReservoirChemistry
from mf6rtm.simulation.solver import initialize_interfaces

DATABASE = Path(__file__).parent / "database" / "phreeqc.dat"
if platform.system() == "Windows":
    LIBMF6 = Path(sys.prefix) / "Scripts" / "libmf6.dll"
else:
    LIBMF6 = Path(sys.prefix) / "bin" / ("libmf6.dylib" if platform.system() == "Darwin" else "libmf6.so")

# 1 m column of 10 cells, 1 m2 across, flow of one pore volume in 10 d (m, d, mol/m3)
NCOL, DELR, POROSITY = 10, 0.1, 0.3
PORE_VOLUME = NCOL * DELR * POROSITY
FLOW = 0.03
VOLUME = 0.3
# MODFLOW 6 takes no solute out at an outlet where the concentration is negative, so the
# charge must stay positive: in a closed loop a negative charge comes back and grows
CHARGE_OFFSET = 1.0


def _run(ws, nper=1, nstp=100, dt=2.0, column_cl=1e-3, reservoir_cl=5e-3, phases=None, returned=1.0, charge_offset=CHARGE_OFFSET):
    """Build and run the column; return the moles at the start and what the reservoir did in every step.

    ``returned`` is the share of the column outflow that goes to the reservoir.
    Below 1 the outlet is an extraction well and the rest leaves through the
    constant head, so the reservoir takes in less water than it gives.
    """
    solutions = Solutions(pd.DataFrame({
        "block": [1, 1, 2, 2],
        "element": ["Na", "Cl", "Na", "Cl"],
        "conc": [column_cl, column_cl, reservoir_cl, reservoir_cl],
    }))
    model = Mup3d("column", solutions, nlay=1, nrow=1, ncol=NCOL)
    model.set_wd(ws)
    model.set_database(DATABASE)
    model.set_charge_offset(charge_offset)
    outlet = "chd" if returned == 1.0 else "wel-out"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.set_recirculating_column(inlet="wel", outlet=outlet, volume=VOLUME, solution=2, phases=phases)
    model.initialize()
    inlet = ChemStress("wel")
    inlet.set_spd([2])
    model.set_chem_stress(inlet)

    sim = flopy.mf6.MFSimulation(sim_name="column", sim_ws=str(model.wd), exe_name="mf6")
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=[(nstp * dt, nstp, 1.0)] * nper, time_units="days")
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    ims = flopy.mf6.ModflowIms(sim, outer_dvclose=1e-10, inner_dvclose=1e-10, rcloserecord=1e-10,
                               linear_acceleration="CG", filename="gwf.ims")
    sim.register_ims_package(ims, ["gwf"])
    grid = dict(nlay=1, nrow=1, ncol=NCOL, delr=DELR, delc=1.0, top=1.0, botm=0.0)
    flopy.mf6.ModflowGwfdis(gwf, length_units="meters", **grid)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0)
    flopy.mf6.ModflowGwfic(gwf, strt=1.0)
    # every period lists the well, so MODFLOW 6 puts the input-file values back each period
    well = [(0, 0, 0), FLOW] + list(model.wel.data[0])
    flopy.mf6.ModflowGwfwel(gwf, pname="wel", auxiliary=model.components,
                            stress_period_data={p: [well] for p in range(nper)})
    flopy.mf6.ModflowGwfchd(gwf, pname="chd", stress_period_data=[[(0, 0, NCOL - 1), 1.0]])
    if returned != 1.0:
        # one cell before the constant head: MODFLOW 6 ignores a well in a constant-head cell
        flopy.mf6.ModflowGwfwel(gwf, pname="wel-out", filename="gwf.welout",
                                stress_period_data=[[(0, 0, NCOL - 2), -returned * FLOW]])
    for component in model.components:
        gwt = flopy.mf6.ModflowGwt(sim, modelname=component)
        imst = flopy.mf6.ModflowIms(sim, outer_dvclose=1e-10, outer_maximum=100, inner_dvclose=1e-10,
                                    inner_maximum=300, rcloserecord=1e-10, linear_acceleration="BICGSTAB",
                                    filename=f"{component}.ims")
        sim.register_ims_package(imst, [component])
        flopy.mf6.ModflowGwtdis(gwt, **grid)
        flopy.mf6.ModflowGwtic(gwt, strt=model.sconc[component])
        flopy.mf6.ModflowGwtmst(gwt, porosity=POROSITY)
        flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
        flopy.mf6.ModflowGwtdsp(gwt, alh=0.01, ath1=0.001)
        flopy.mf6.ModflowGwtssm(gwt, sources=[["wel", "AUX", component]])
        flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb=component,
                                filename=f"{component}.gwfgwt")
    sim.write_simulation(silent=True)

    with working_dir(model.wd):
        mf6rtm = initialize_interfaces(model.wd, libname=LIBMF6)
        mf6rtm.charge_offset = charge_offset
        reservoir = mf6rtm.recirculating_column
        steps = []
        end_step = reservoir.end_step

        def record(react=True):
            end_step(react=react)
            mf6api = mf6rtm.mf6api
            steps.append({
                "volume": reservoir.volume,
                "conc": dict(zip(reservoir.components, reservoir.conc)),
                "budget": reservoir.last_budget,
                "column": {c: np.array(mf6api.get_value(f"{c.upper()}/X")) for c in reservoir.components},
                "chd_flow": float(mf6api.get_value("GWF/CHD/SIMVALS")[0]),
                "pH": reservoir.chemistry.selected_output()["solution_ph"],
            })

        reservoir.end_step = record
        try:
            assert mf6rtm.solve()
        except Exception:
            # a run that stops midway must still release MODFLOW 6, or the next test crashes
            mf6rtm.mf6api.finalize()
            raise
    # the start water as MODFLOW 6 holds it (1e-3 mol/kgw is a little under 1 mol/m3)
    start = {c: float(np.sum(model.sconc[c]) * POROSITY * DELR + VOLUME * model.wel.data[0][i])
             for i, c in enumerate(model.components)}
    start["column"] = {c: float(np.sum(model.sconc[c]) * POROSITY * DELR) for c in model.components}
    return start, steps


def start_reservoir(start, component):
    """Start concentration of the reservoir, from the moles at the start and the column's share."""
    return (start[component] - start["column"][component]) / VOLUME


def _column_moles(step, component):
    return float(step["column"][component].sum() * POROSITY * DELR)


def _total_moles(step, component):
    return _column_moles(step, component) + step["volume"] * step["conc"][component]


def test_closed_loop_keeps_the_tracer_mass_and_ends_uniform(tmp_path):
    start, steps = _run(tmp_path)
    assert start["Cl"] == pytest.approx(PORE_VOLUME * 1.0 + VOLUME * 5.0, rel=0.01)  # column near 1 mol/m3, reservoir near 5
    totals = np.array([_total_moles(step, "Cl") for step in steps])
    # PHREEQC hands the reservoir water back changed by a few parts per billion each step
    assert totals == pytest.approx(start["Cl"], rel=1e-6)
    uniform = start["Cl"] / (PORE_VOLUME + VOLUME)
    assert steps[-1]["conc"]["Cl"] == pytest.approx(uniform, rel=1e-4)
    assert steps[-1]["column"]["Cl"] == pytest.approx(uniform, rel=1e-4)
    assert steps[-1]["volume"] == pytest.approx(VOLUME, rel=1e-8)


def test_half_the_step_shows_a_small_lag(tmp_path):
    """The inlet sees the reservoir one step late; halving the step must change little."""
    _, coarse = _run(tmp_path / "coarse", nstp=20, dt=2.0)
    _, fine = _run(tmp_path / "fine", nstp=40, dt=1.0)
    for day in (10, 20, 40):
        a = coarse[day // 2 - 1]["conc"]["Cl"]
        b = fine[day - 1]["conc"]["Cl"]
        print(f"reservoir Cl at day {day}: dt 2 d {a:.4f}, dt 1 d {b:.4f}, apart {abs(a - b) / b:.2%}")
        assert a == pytest.approx(b, rel=0.05)


def test_reservoir_open_to_air_has_the_ph_phreeqc_gives(tmp_path):
    air = pd.DataFrame({"phase": ["O2(g)", "CO2(g)"], "si": [-0.68, -3.4], "m0": [10.0, 10.0]})
    _, steps = _run(tmp_path, nstp=20, column_cl=1e-3, reservoir_cl=1e-3, phases=air)
    reference = ReservoirChemistry(DATABASE, tmp_path / "phinp.dat", solution=2, phases_block=1)
    reference.react(reference.start_concentrations())
    assert steps[-1]["pH"] == pytest.approx(reference.selected_output()["solution_ph"], abs=0.01)
    assert steps[-1]["pH"] == pytest.approx(5.6, abs=0.1)
    # the column had no carbon; the reservoir feeds it through the inlet, from step 2 on:
    # step 1 injects the start water, which has not met the air yet
    carbon = [float(step["column"]["C"][0]) for step in steps]
    assert carbon[0] == pytest.approx(0.0, abs=1e-12)
    assert carbon[1] > 0.0 and carbon[-1] > carbon[1]


def test_unequal_flows_change_the_volume_and_lose_no_mass(tmp_path):
    """Only 90% of the outflow goes to the reservoir; the rest leaves through the constant head."""
    nstp, dt = 15, 2.0
    start, steps = _run(tmp_path, nper=2, nstp=nstp, dt=dt, returned=0.9)
    assert steps[-1]["volume"] == pytest.approx(VOLUME - 0.1 * FLOW * 2 * nstp * dt, rel=1e-6)
    # Cl that left through the constant head, at the concentration of the last cell
    lost = np.cumsum([-step["chd_flow"] * dt * step["column"]["Cl"][-1] for step in steps])
    totals = np.array([_total_moles(step, "Cl") for step in steps]) + lost
    assert totals == pytest.approx(start["Cl"], rel=1e-6)
    # the second period lists the well again: the inlet must still get reservoir water
    first_of_period_2 = steps[nstp]
    chloride = list(steps[0]["conc"]).index("Cl")
    assert first_of_period_2["budget"]["to_column"][chloride] == pytest.approx(
        FLOW * dt * steps[nstp - 1]["conc"]["Cl"], rel=1e-9)


def test_run_without_a_charge_offset_stops_at_the_start(tmp_path):
    """The start water has a slightly negative charge; in the closed loop it would grow."""
    with pytest.raises(ValueError, match="charge of the reservoir is not positive.*set_charge_offset"):
        _run(tmp_path, nstp=3, charge_offset=0.0)


def test_run_writes_the_reservoir_output_and_budget(tmp_path):
    air = pd.DataFrame({"phase": ["O2(g)", "CO2(g)"], "si": [-0.68, -3.4], "m0": [10.0, 10.0]})
    nstp, dt = 10, 2.0
    start, steps = _run(tmp_path, nstp=nstp, dt=dt, phases=air)
    sout = pd.read_csv(tmp_path / "sout_recirculating_column.csv")
    ledger = pd.read_csv(tmp_path / "recirculating_column_budget.csv")
    grid = pd.read_csv(tmp_path / "sout.csv")
    # same columns as sout.csv, without the cell columns
    assert list(sout.columns) == [c for c in grid.columns if c not in ("cell", "layer", "row", "col")]
    assert sout["time_d"].tolist() == pytest.approx(np.arange(1, nstp + 1) * dt)
    assert sout["solution_ph"].iloc[-1] == pytest.approx(steps[-1]["pH"])
    assert len(ledger) == nstp * len(steps[0]["conc"])
    chloride = ledger[ledger["component"] == "Cl"]
    assert chloride["stored"].iloc[-1] == pytest.approx(steps[-1]["volume"] * steps[-1]["conc"]["Cl"])
    # the reservoir's own budget closes over the run
    change = chloride["from_column"].sum() - chloride["to_column"].sum() + chloride["reaction"].sum()
    assert chloride["stored"].iloc[-1] - VOLUME * start_reservoir(start, "Cl") == pytest.approx(change, abs=1e-12)
