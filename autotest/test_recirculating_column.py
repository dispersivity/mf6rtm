import tempfile
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import toml

from mf6rtm.config import MF6RTMConfig
from mf6rtm.mup3d.base import ChemStress, EquilibriumPhases, KineticPhases, Mup3d, Solutions
from mf6rtm.simulation.recirculating_column import RecirculatingColumn, ReservoirChemistry, budget, mix
from mf6rtm.simulation.solver import Mf6RTM

DATABASE = Path(__file__).parent / "database" / "phreeqc.dat"

# pure water, a salt water, air (block 101) and a CO2 supply that runs out (block 102)
PHINP = """SOLUTION 1
    temp 25
    pH 7
END
SOLUTION 2
    temp 25
    pH 7 charge
    Na 1
    Cl 1
END
EQUILIBRIUM_PHASES 101
    CO2(g) -3.4 10
    O2(g) -0.68 10
END
EQUILIBRIUM_PHASES 102
    CO2(g) -3.4 1e-6
END
"""


@pytest.fixture
def phinp(tmp_path):
    path = tmp_path / "phinp.dat"
    path.write_text(PHINP)
    return path

# 1 L reservoir, 0.1 L/h through it, 1 h step (m3, m3/h, h)
VOLUME = 1.0e-3
FLOW = 1.0e-4
DT = 1.0


def test_mix_equal_flows_keeps_the_volume():
    volume, conc = mix(VOLUME, np.array([10.0]), FLOW, np.array([0.0]), FLOW, np.array([10.0]), DT)
    assert volume == pytest.approx(VOLUME)
    assert conc == pytest.approx([9.0])


def test_mix_unequal_flows_change_the_volume():
    volume, conc = mix(VOLUME, np.array([10.0]), FLOW, np.array([0.0]), 0.9 * FLOW, np.array([10.0]), DT)
    assert volume == pytest.approx(1.01e-3)
    assert conc == pytest.approx([9.1 / 1.01])


def test_mix_uses_the_injected_concentration():
    """The water taken out leaves at what MODFLOW 6 injected, not at the reservoir value."""
    _, conc = mix(VOLUME, np.array([10.0]), FLOW, np.array([0.0]), FLOW, np.array([8.0]), DT)
    assert conc == pytest.approx([9.2])


def test_mix_keeps_a_constant_offset():
    """The charge offset is added to every concentration, so it must come out unchanged."""
    conc, from_column, to_column = np.array([10.0, 2.0]), np.array([0.0, 5.0]), np.array([10.0, 2.0])
    _, plain = mix(VOLUME, conc, FLOW, from_column, 0.5 * FLOW, to_column, DT)
    _, shifted = mix(VOLUME, conc + 100.0, FLOW, from_column + 100.0, 0.5 * FLOW, to_column + 100.0, DT)
    assert shifted == pytest.approx(plain + 100.0)


def test_mix_does_not_change_its_inputs():
    conc = np.array([10.0])
    mix(VOLUME, conc, FLOW, np.array([0.0]), FLOW, np.array([10.0]), DT)
    assert conc == pytest.approx([10.0])


def test_mix_raises_when_the_step_takes_more_than_the_reservoir_holds():
    with pytest.raises(ValueError, match=r"would run empty at step 12 \(period 1\).*Use steps of 10 or shorter"):
        mix(VOLUME, np.array([10.0]), FLOW, np.array([0.0]), FLOW, np.array([10.0]), 15.0, where="step 12 (period 1)")


def test_mix_raises_when_nothing_is_left():
    with pytest.raises(ValueError, match="would run empty"):
        mix(VOLUME, np.array([10.0]), 0.0, np.array([0.0]), FLOW, np.array([10.0]), 10.0)


def test_budget_closes():
    """Stored at the end = stored before + in from the column - out to the column + reaction."""
    conc = np.array([10.0, 2.0])
    from_column, to_column = np.array([0.0, 5.0]), np.array([10.0, 2.0])
    volume, mixed = mix(VOLUME, conc, FLOW, from_column, 0.9 * FLOW, to_column, DT)
    reacted = mixed + np.array([0.5, -0.1])
    row = budget(volume, mixed, reacted, FLOW, from_column, 0.9 * FLOW, to_column, DT)
    assert row["volume"] == pytest.approx(volume)
    assert row["from_column"] == pytest.approx(FLOW * DT * from_column)
    assert row["to_column"] == pytest.approx(0.9 * FLOW * DT * to_column)
    assert row["reaction"] == pytest.approx(volume * np.array([0.5, -0.1]))
    stored_before = VOLUME * conc
    assert row["stored"] == pytest.approx(stored_before + row["from_column"] - row["to_column"] + row["reaction"])


def test_budget_without_reaction_has_zero_reaction():
    volume, mixed = mix(VOLUME, np.array([10.0]), FLOW, np.array([0.0]), FLOW, np.array([10.0]), DT)
    row = budget(volume, mixed, mixed, FLOW, np.array([0.0]), FLOW, np.array([10.0]), DT)
    assert row["reaction"] == pytest.approx([0.0])
    assert row["stored"] == pytest.approx([9.0e-3])


# ---------------------------------------------------------------- reservoir chemistry
def test_reservoir_starts_as_the_solution_is_typed(phinp):
    """The start water has not met the phases: pure water holds no carbon and stays at pH 7."""
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=1, phases_block=101)
    start = dict(zip(reservoir.components, reservoir.start_concentrations()))
    assert start["C"] == 0.0
    assert start["H"] == pytest.approx(110.68, rel=1e-3)  # mol/L, water included


def test_pure_water_open_to_air_ends_near_ph_5_6(phinp):
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=1, phases_block=101)
    reacted = dict(zip(reservoir.components, reservoir.react(reservoir.start_concentrations())))
    output = reservoir.selected_output()
    assert output["solution_ph"] == pytest.approx(5.61, abs=0.02)
    assert output["solution_pe"] > 12.0  # oxic
    assert reacted["C"] == pytest.approx(1.6e-5, rel=0.05)


def test_without_phases_the_water_comes_back_unchanged(phinp):
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=2)
    start = reservoir.start_concentrations()
    assert reservoir.react(start) == pytest.approx(start, rel=1e-9, abs=1e-12)


def test_react_uses_the_water_it_is_given(phinp):
    """The reservoir reacts the mixed water, not its start solution."""
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=2)
    water = reservoir.start_concentrations()
    water[reservoir.components.index("Cl")] *= 0.5
    water[reservoir.components.index("Na")] *= 0.5
    assert reservoir.react(water) == pytest.approx(water, rel=1e-9, abs=1e-12)


def test_phases_are_reset_every_step(phinp):
    """A supply of 1e-6 mol CO2 is all taken in one step, and is there again in the next."""
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=1, phases_block=102)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    for _ in range(3):
        assert reservoir.react(start)[carbon] == pytest.approx(1.0e-6, rel=1e-6)


@pytest.mark.parametrize("componenth2o", [False, True])
def test_components_follow_the_h2o_setting(phinp, componenth2o):
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=1, phases_block=101, componenth2o=componenth2o)
    assert ("H2O" in reservoir.components) is componenth2o
    reservoir.react(reservoir.start_concentrations())
    assert reservoir.selected_output()["solution_ph"] == pytest.approx(5.61, abs=0.02)


def test_selected_output_has_the_columns_of_the_grid_output(phinp):
    """With the grid's output settings the reservoir reports what sout.csv reports."""
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=2, phases_block=101,
                                   output_vars=[("SolutionProperties", "true"), ("SolutionTotalMolalities", "true")])
    reservoir.react(reservoir.start_concentrations())
    output = reservoir.selected_output()
    assert list(output)[:2] == ["solution_ph", "solution_pe"]
    assert output["solution_total_molality_Cl"] == pytest.approx(1.0e-3, rel=1e-3)  # mol/kgw


def test_selected_output_uses_a_block_of_the_phreeqc_input(tmp_path):
    """When the PHREEQC input has its own SELECTED_OUTPUT, as with a postfix file, that one is reported."""
    path = tmp_path / "phinp.dat"
    path.write_text(PHINP + "SELECTED_OUTPUT 1\n    -reset false\n    -pH true\n    -totals Cl\nEND\n")
    reservoir = ReservoirChemistry(DATABASE, path, solution=2, output_vars=[("AddOutputVars", "false")])
    reservoir.react(reservoir.start_concentrations())
    assert list(reservoir.selected_output()) == ["pH", "Cl(mol/kgw)"]


def test_undefined_solution_raises(phinp):
    with pytest.raises(RuntimeError, match="InitialPhreeqc2Module"):
        ReservoirChemistry(DATABASE, phinp, solution=7)


def test_missing_input_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="phinp.dat"):
        ReservoirChemistry(DATABASE, tmp_path / "phinp.dat", solution=1)


# ---------------------------------------------------------------- reservoir rates
def _reservoir_with_rates(folder, rate, m0, name="CO2(g)", formula="CO2 1", solution=1, extra="", **settings):
    """A 1 L reservoir with one rate. Block 1 is the grid's, block 4 the reservoir's."""
    path = folder / "phinp.dat"
    path.write_text(
        f"{PHINP}KINETICS 1\n    Pyrite\n        -m0 3\nEND\n"
        f"KINETICS 4\n    {name}\n        -m0 {m0}\n        -formula {formula}\nEND\n"
        f"RATES\nPyrite\n-start\n10 SAVE 0\n-end\n{name}\n-start\n10 SAVE {rate}\n-end\nEND\n{extra}")
    arguments = dict(solution=solution, kinetics_block=4, volume=1.0e-3)
    arguments.update(settings)
    return ReservoirChemistry(DATABASE, path, **arguments)


@pytest.mark.parametrize("dt", [0.0, 1000.0, 2500.0])
def test_rate_runs_over_the_given_time(tmp_path, dt):
    reservoir = _reservoir_with_rates(tmp_path, "1e-9*TIME", m0=1)
    reacted = reservoir.react(reservoir.start_concentrations(), dt=dt)
    assert reacted[reservoir.components.index("C")] == pytest.approx(1.0e-9 * dt, rel=1e-6, abs=1e-15)


def test_rate_reads_the_run_time(tmp_path):
    """A rate of 1e-12 * TOTAL_TIME gives 0.5e-12 * (end**2 - start**2) in each call."""
    reservoir = _reservoir_with_rates(tmp_path, "1e-12*TOTAL_TIME*TIME", m0=1)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    for begin, end in ((0.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0)):
        gained = reservoir.react(start, dt=end - begin, time=end)[carbon]
        assert gained == pytest.approx(0.5e-12 * (end**2 - begin**2), rel=1e-5)


def test_kinetic_supply_runs_out(tmp_path):
    """2.5e-6 mol at 1e-6 mol per step: the third step gives half and the fourth nothing."""
    reservoir = _reservoir_with_rates(tmp_path, "1e-9*TIME", m0=2.5e-6)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    gained = [reservoir.react(start, dt=1000.0)[carbon] for _ in range(4)]
    assert gained == pytest.approx([1.0e-6, 1.0e-6, 0.5e-6, 0.0], rel=1e-6, abs=1e-12)


def test_kinetic_solid_builds_up_from_zero(tmp_path):
    reservoir = _reservoir_with_rates(tmp_path, "-1e-9*TIME", m0=0, name="Halite", formula="NaCl 1", solution=2)
    assert reservoir.kinetic_moles() == {"Halite": 0.0}
    water = reservoir.start_concentrations()
    for step in (1, 2, 3):
        water = reservoir.react(water, dt=1000.0)
        assert reservoir.kinetic_moles()["Halite"] == pytest.approx(step * 1.0e-6, rel=1e-6)
    assert water[reservoir.components.index("Cl")] == pytest.approx(
        reservoir.start_concentrations()[reservoir.components.index("Cl")] - 3.0e-6, rel=1e-6)


def test_phases_are_refilled_while_kinetic_moles_are_kept(tmp_path):
    reservoir = _reservoir_with_rates(tmp_path, "1e-9*TIME", m0=1e-5, name="Halite", formula="NaCl 1",
                                      phases_block=102)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    for step in (1, 2, 3):
        assert reservoir.react(start, dt=1000.0)[carbon] == pytest.approx(1.0e-6, rel=1e-6)
        assert reservoir.kinetic_moles()["Halite"] == pytest.approx(1.0e-5 - step * 1.0e-6, rel=1e-6)


def test_volume_change_keeps_the_total_kinetic_moles(tmp_path):
    """0.01 mol/L in 1 L is 0.01 mol, whatever the volume does later."""
    reservoir = _reservoir_with_rates(tmp_path, "0", m0=0.01)
    start = reservoir.start_concentrations()
    for volume in (0.5e-3, 0.7e-3, 2.0e-3):
        reservoir.react(start, dt=1000.0, volume=volume)
        assert reservoir.kinetic_moles()["CO2(g)"] == pytest.approx(0.01, rel=1e-12)


def test_rate_sees_the_moles_per_litre_of_the_new_volume(tmp_path):
    """The same solid in half the water is twice as much per litre, so M doubles."""
    reservoir = _reservoir_with_rates(tmp_path, "1e-4", m0=1e-4)
    start = reservoir.start_concentrations()
    gained = reservoir.react(start, dt=1.0, volume=0.5e-3)[reservoir.components.index("C")]
    # the rate asks for 1e-4 mol per litre per call and 2e-4 is there, so half is left
    assert gained == pytest.approx(1.0e-4, rel=1e-6)
    assert reservoir.kinetic_moles()["CO2(g)"] == pytest.approx(0.5e-4, rel=1e-6)


def test_volume_change_keeps_m_over_m0(tmp_path):
    """Rates often use M/M0 as the fraction of solid left; water added or lost must not change it."""
    reservoir = _reservoir_with_rates(tmp_path, "1e-9*(M/M0)*TIME", m0=1)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    for volume in (1.0e-3, 0.5e-3, 2.0e-3):
        assert reservoir.react(start, dt=1000.0, volume=volume)[carbon] == pytest.approx(1.0e-6, rel=1e-5)


def test_rate_reads_the_current_volume(tmp_path):
    reservoir = _reservoir_with_rates(tmp_path, '1e-6*CALC_VALUE("reservoir_volume")*TIME', m0=1)
    carbon = reservoir.components.index("C")
    start = reservoir.start_concentrations()
    assert reservoir.react(start, dt=1000.0)[carbon] == pytest.approx(1.0e-6, rel=1e-6)
    assert reservoir.react(start, dt=1000.0, volume=2.5e-3)[carbon] == pytest.approx(2.5e-6, rel=1e-6)
    # no volume given: it stays as it was
    assert reservoir.react(start, dt=1000.0)[carbon] == pytest.approx(2.5e-6, rel=1e-6)


@pytest.mark.parametrize("number", [1, 400])
def test_kinetic_moles_next_to_an_own_selected_output(tmp_path, number):
    """The user's output block stays the one that is reported, also when its number is high."""
    extra = f"SELECTED_OUTPUT {number}\n    -reset false\n    -pH true\nEND\n"
    reservoir = _reservoir_with_rates(tmp_path, "1e-9*TIME", m0=1, extra=extra,
                                      output_vars=[("AddOutputVars", "false")])
    reservoir.react(reservoir.start_concentrations(), dt=1000.0)
    assert reservoir.output_columns() == ["pH"]
    assert list(reservoir.selected_output()) == ["pH"]
    assert reservoir.kinetic_moles()["CO2(g)"] == pytest.approx(1.0 - 1.0e-6, rel=1e-12)
    assert list(reservoir.selected_output()) == ["pH"]


def test_without_rates_there_are_no_kinetic_moles(phinp):
    reservoir = ReservoirChemistry(DATABASE, phinp, solution=1, phases_block=101)
    assert reservoir.kinetic_moles() == {}


def test_rates_need_the_start_volume(tmp_path):
    with pytest.raises(ValueError, match="start volume"):
        _reservoir_with_rates(tmp_path, "0", m0=1, volume=None)


def test_missing_kinetics_block_raises(tmp_path):
    with pytest.raises(ValueError, match="no KINETICS 7 block"):
        _reservoir_with_rates(tmp_path, "0", m0=1, kinetics_block=7)


# ---------------------------------------------------------------- setup side
def _air():
    return pd.DataFrame({"phase": ["O2(g)", "CO2(g)"], "si": [-0.68, -3.4], "m0": [10.0, 10.0]})


def _model(tmp_path, equilibrium_phases=None):
    """A 4-cell model with two NaCl solutions, not yet initialized."""
    solutions = Solutions(pd.DataFrame({
        "block": [1, 1, 2, 2],
        "element": ["Na", "Cl", "Na", "Cl"],
        "conc": [1e-3, 1e-3, 2e-3, 2e-3],
    }))
    model = Mup3d("column", solutions, nlay=1, nrow=1, ncol=4)
    model.set_wd(tmp_path)
    model.set_database(DATABASE)
    if equilibrium_phases is not None:
        model.set_equilibrium_phases(equilibrium_phases)
    return model


def _set(model, **changes):
    """set_recirculating_column with good input, the experimental warning silenced."""
    arguments = dict(inlet="wel-1", outlet="chd-1", volume=0.001, solution=2, phases=_air())
    arguments.update(changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.set_recirculating_column(**arguments)


def _block(script, number, keyword="EQUILIBRIUM_PHASES"):
    """Lines of block <number> of a keyword in a PHREEQC script."""
    lines = script.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == [keyword, str(number)])
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == "END")
    return lines[start + 1:end]


def test_setup_warns_that_it_is_experimental(tmp_path):
    with pytest.warns(UserWarning, match="experimental and meant for recirculating column experiments"):
        _model(tmp_path).set_recirculating_column(inlet="wel-1", outlet="chd-1", volume=0.001, solution=2)


def test_setup_writes_the_phases_block_and_the_config_section(tmp_path):
    model = _model(tmp_path)
    section = _set(model)
    model.initialize()
    assert section == {"inlet": "wel-1", "outlet": "chd-1", "volume": 0.001, "solution": 2, "substeps": 1}
    lines = [line.split() for line in _block((tmp_path / "phinp.dat").read_text(), 1)]
    assert [line[0] for line in lines] == ["O2(g)", "CO2(g)"]
    assert [[float(value) for value in line[1:]] for line in lines] == [[-0.68, 10.0], [-3.4, 10.0]]
    written = toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]
    assert written == {"inlet": "wel-1", "outlet": "chd-1", "volume": 0.001, "solution": 2, "substeps": 1,
                       "phases_block": 1}


def test_setup_makes_the_gas_elements_components(tmp_path):
    """The column has no carbon; CO2(g) in the reservoir must still make C a component."""
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    assert "C" in model.components


def test_setup_keeps_the_reservoir_phases_out_of_the_grid_blocks(tmp_path):
    grid = EquilibriumPhases(pd.DataFrame({"block": [1, 3], "phase": ["Calcite", "Calcite"],
                                           "si": [0.0, 0.0], "m0": [1.0, 0.0]}), ic=1)
    model = _model(tmp_path, grid)
    _set(model)
    model.initialize()
    script = (tmp_path / "phinp.dat").read_text()
    assert toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]["phases_block"] == 4
    assert [line.split()[0] for line in _block(script, 4)] == ["O2(g)", "CO2(g)"]
    for number in (1, 3):
        assert [line.split()[0] for line in _block(script, number)] == ["Calcite"]


def test_setup_writes_a_constraint(tmp_path):
    phases = pd.DataFrame({"phase": ["CO2(g)", "Calcite"], "si": [-3.4, 0.0], "m0": [10.0, 0.0],
                           "constraint": [None, "precipitate_only"]})
    model = _model(tmp_path)
    _set(model, phases=phases)
    model.initialize()
    calcite = _block((tmp_path / "phinp.dat").read_text(), 1)[1].split()
    assert [calcite[0], float(calcite[1]), float(calcite[2]), calcite[3]] == ["Calcite", 0.0, 0.0, "precipitate_only"]


def test_setup_without_phases_writes_no_block(tmp_path):
    model = _model(tmp_path)
    _set(model, phases=None)
    model.initialize()
    assert "EQUILIBRIUM_PHASES" not in (tmp_path / "phinp.dat").read_text()
    assert "phases_block" not in toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]


def test_setup_section_survives_a_new_config(tmp_path):
    """set_config replaces the config object; the section must still be written."""
    model = _model(tmp_path)
    _set(model)
    model.set_config(reactive_timing="all")
    model.initialize()
    assert "recirculating_column" in toml.load(tmp_path / "mf6rtm.toml")


def test_no_section_when_not_set(tmp_path):
    model = _model(tmp_path)
    model.initialize()
    assert "recirculating_column" not in toml.load(tmp_path / "mf6rtm.toml")
    assert getattr(MF6RTMConfig.from_toml_file(tmp_path / "mf6rtm.toml"), "recirculating_column", None) is None


def test_config_reads_the_section_back(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    config = MF6RTMConfig.from_toml_file(tmp_path / "mf6rtm.toml")
    assert config.recirculating_column == {"inlet": "wel-1", "outlet": "chd-1", "volume": 0.001,
                                           "solution": 2, "substeps": 1, "phases_block": 1}


def test_setup_after_initialize_raises(tmp_path):
    model = _model(tmp_path)
    model.initialize()
    with pytest.raises(RuntimeError, match=r"Call set_recirculating_column\(\) before model.initialize\(\)"):
        _set(model)


def test_setup_twice_raises(tmp_path):
    model = _model(tmp_path)
    _set(model)
    with pytest.raises(ValueError, match="Only one recirculating column reservoir is supported"):
        _set(model)


def test_setup_same_inlet_and_outlet_raises(tmp_path):
    with pytest.raises(ValueError, match="inlet and outlet are both 'wel-1'; they must be two packages"):
        _set(_model(tmp_path), outlet="WEL-1")


@pytest.mark.parametrize("volume", [0, -1, "big", None, True])
def test_setup_bad_volume_raises(tmp_path, volume):
    with pytest.raises(ValueError, match=r"volume must be a number above 0 \(m3\), got"):
        _set(_model(tmp_path), volume=volume)


@pytest.mark.parametrize("substeps", [10, np.int64(10)])
def test_setup_writes_the_substeps(tmp_path, substeps):
    model = _model(tmp_path)
    assert _set(model, substeps=substeps)["substeps"] == 10
    model.initialize()
    written = toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]["substeps"]
    assert written == 10 and type(written) is int


@pytest.mark.parametrize("substeps", [0, -1, 2.5, 10.0, "10", None, True])
def test_setup_bad_substeps_raises(tmp_path, substeps):
    with pytest.raises(ValueError, match="substeps must be a whole number of 1 or more, got"):
        _set(_model(tmp_path), substeps=substeps)


@pytest.mark.parametrize("config_first", [True, False])
def test_setup_substeps_with_skipped_reaction_steps_raises(tmp_path, config_first):
    """The order of set_config and set_recirculating_column must not matter."""
    model = _model(tmp_path)
    calls = [lambda: model.set_config(reactive_timing="user", reactive_tsteps=[(1, 1), (1, 3)]),
             lambda: _set(model, substeps=10)]
    for call in calls if config_first else calls[::-1]:
        call()
    with pytest.raises(ValueError, match="substeps above 1 needs reactions at every time step"):
        model.initialize()
    assert not (tmp_path / "mf6rtm.toml").exists()


def test_setup_one_substep_may_skip_reaction_steps(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.set_config(reactive_timing="user", reactive_tsteps=[(1, 1), (1, 3)])
    model.initialize()
    assert toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]["substeps"] == 1


def test_setup_undefined_solution_raises(tmp_path):
    with pytest.raises(ValueError, match=r"refers to undefined solution 7; defined solutions are \[1, 2\]"):
        _set(_model(tmp_path), solution=7)


def test_setup_phases_as_dict_raises(tmp_path):
    with pytest.raises(TypeError, match="phases must be a DataFrame with a 'phase' column, got dict"):
        _set(_model(tmp_path), phases={"O2(g)": -0.68})


def test_setup_phases_with_block_column_raises(tmp_path):
    phases = _air().assign(block=1)
    with pytest.raises(ValueError, match="phases take no 'block' column; the reservoir has one block"):
        _set(_model(tmp_path), phases=phases)


def test_setup_duplicate_phase_raises_as_for_equilibrium_phases(tmp_path):
    phases = pd.DataFrame({"phase": ["O2(g)", "O2(g)"], "si": [-0.68, -0.7], "m0": [10.0, 10.0]})
    with pytest.raises(ValueError, match="appears more than once"):
        _set(_model(tmp_path), phases=phases)


def test_setup_phase_not_in_database_raises(tmp_path):
    model = _model(tmp_path)
    _set(model, phases=pd.DataFrame({"phase": ["O3(g)"], "si": [-1.0], "m0": [10.0]}))
    with pytest.raises(ValueError, match=r"Recirculating column phase 'O3\(g\)' is not in the database"):
        model.initialize()


def _rates():
    return pd.DataFrame({"rate": ["Calcite", "CO2(g)"], "m0": [0.0, 10.0], "parm1": [1e-8, 2e-5],
                         "parm2": [np.nan, 1e-3], "formula": [None, "CO2 1"], "tol": [1e-8, np.nan]})


def _grid_kinetics():
    return KineticPhases(pd.DataFrame({"block": [1, 3], "rate": ["Pyrite", "Pyrite"], "m0": [0.1, 0.2]}), ic=1)


def test_setup_writes_the_kinetics_block_and_its_number(tmp_path):
    model = _model(tmp_path)
    _set(model, kinetics=_rates())
    model.initialize()
    lines = [line.split() for line in _block((tmp_path / "phinp.dat").read_text(), 1, "KINETICS")]
    assert lines == [
        ["Calcite"], ["-m0", "0.00000e+00"], ["-parms", "1.00000e-08"], ["-tol", "1.00000e-08"],
        ["CO2(g)"], ["-m0", "1.00000e+01"], ["-parms", "2.00000e-05", "1.00000e-03"], ["-formula", "CO2", "1"],
    ]
    section = toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]
    assert section == {"inlet": "wel-1", "outlet": "chd-1", "volume": 0.001, "solution": 2,
                       "substeps": 1, "phases_block": 1, "kinetics_block": 1}


def test_setup_writes_the_kinetics_settings(tmp_path):
    settings = pd.DataFrame({"cvode": [True], "cvode_order": [5], "note": ["leach tank"]})
    model = _model(tmp_path)
    _set(model, kinetics=_rates(), kinetics_settings=settings)
    model.initialize()
    script = (tmp_path / "phinp.dat").read_text()
    lines = [line.split() for line in _block(script, 1, "KINETICS")]
    assert lines[-2:] == [["-cvode", "true"], ["-cvode_order", "5"]]
    assert "KINETICS 1 leach tank" in script


def test_setup_kinetics_without_phases(tmp_path):
    model = _model(tmp_path)
    _set(model, phases=None, kinetics=_rates())
    model.initialize()
    assert "EQUILIBRIUM_PHASES" not in (tmp_path / "phinp.dat").read_text()
    section = toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]
    assert section["kinetics_block"] == 1
    assert "phases_block" not in section


def test_setup_lets_a_rate_read_the_start_volume(tmp_path):
    """The block written at setup must work in the grid's PHREEQC and in the reservoir's."""
    (tmp_path / "rates.phqr").write_text(
        'RATES\nCalcite\n-start\n10 SAVE 1e-6*CALC_VALUE("reservoir_volume")*TIME\n-end\nEND\n')
    model = _model(tmp_path)
    model.set_postfix(str(tmp_path / "rates.phqr"))
    _set(model, phases=None, volume=0.004,
         kinetics=pd.DataFrame({"rate": ["Calcite"], "m0": [1.0], "formula": ["KBr 1"]}))
    model.initialize()
    lines = (tmp_path / "phinp.dat").read_text().splitlines()
    start = lines.index("CALCULATE_VALUES")
    assert [line.split() for line in lines[start + 1:start + 5]] == [
        ["reservoir_volume"], ["-start"], ["10", "SAVE", "0.004"], ["-end"]]
    reservoir = ReservoirChemistry(DATABASE, tmp_path / "phinp.dat", solution=2, kinetics_block=1, volume=0.004)
    reacted = reservoir.react(reservoir.start_concentrations(), dt=1000.0)
    assert reacted[reservoir.components.index("Br")] == pytest.approx(4.0e-6, rel=1e-6)


def test_setup_without_kinetics_writes_no_block(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    script = (tmp_path / "phinp.dat").read_text()
    assert "KINETICS" not in script
    assert "CALCULATE_VALUES" not in script
    assert "kinetics_block" not in toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]


def test_setup_keeps_the_reservoir_rates_out_of_the_grid_blocks(tmp_path):
    model = _model(tmp_path)
    (tmp_path / "rates.phqr").write_text("RATES\nPyrite\n-start\n10 SAVE 0\n-end\nEND\n")
    model.set_postfix(str(tmp_path / "rates.phqr"))
    model.set_phases(_grid_kinetics())
    _set(model, kinetics=_rates())
    model.initialize()
    script = (tmp_path / "phinp.dat").read_text()
    assert toml.load(tmp_path / "mf6rtm.toml")["recirculating_column"]["kinetics_block"] == 4
    names = [line.split()[0] for line in _block(script, 4, "KINETICS") if "-" not in line.split()[0]]
    assert names == ["Calcite", "CO2(g)"]
    for number in (1, 3):
        assert [line.split()[0] for line in _block(script, number, "KINETICS")] == ["Pyrite", "-m0"]


def test_setup_makes_the_elements_of_a_rate_components(tmp_path):
    """The column has no potassium; a rate that releases KBr in the reservoir must bring K and Br in."""
    model = _model(tmp_path)
    _set(model, phases=None, kinetics=pd.DataFrame({"rate": ["Calcite"], "m0": [1.0], "formula": ["KBr 1"]}))
    model.initialize()
    assert {"K", "Br"} <= set(model.components)


@pytest.mark.parametrize("changes, error, message", [
    ({"kinetics": {"Calcite": 1.0}}, TypeError, "kinetics must be a DataFrame with a 'rate' column, got dict"),
    ({"kinetics": pd.DataFrame({"phase": ["Calcite"], "m0": [1.0]})}, TypeError, "with a 'rate' column"),
    ({"kinetics": _rates().assign(block=1)}, ValueError, "kinetics take no 'block' column; the reservoir has one"),
    ({"kinetics": _rates().iloc[:0]}, ValueError, "kinetics table has no rows"),
    ({"kinetics": pd.DataFrame({"rate": ["Calcite"] * 2, "m0": [1.0, 2.0]})}, ValueError, "appears more than once"),
    ({"kinetics": pd.DataFrame({"rate": ["Calcite"], "m0": [np.nan]})}, ValueError, "Empty 'm0' for Calcite"),
    ({"kinetics_settings": pd.DataFrame({"cvode": [True]})}, ValueError, "kinetics_settings needs a kinetics table"),
    ({"kinetics": _rates(), "kinetics_settings": {"cvode": True}}, TypeError,
     "kinetics_settings must be a DataFrame, got dict"),
    ({"kinetics": _rates(), "kinetics_settings": pd.DataFrame({"block": [1], "cvode": [True]})}, ValueError,
     "kinetics_settings take no 'block' column"),
    ({"kinetics": _rates(), "kinetics_settings": pd.DataFrame({"cvode": [True, False]})}, ValueError,
     "kinetics_settings must have one row, got 2"),
    ({"kinetics": _rates(), "kinetics_settings": pd.DataFrame({"cvode_order": [5]})}, ValueError,
     "need 'cvode' = True"),
    ({"kinetics": _rates(), "kinetics_settings": pd.DataFrame({"steps": [10]})}, ValueError,
     "'steps' is not supported"),
])
def test_setup_bad_kinetics_raises(tmp_path, changes, error, message):
    model = _model(tmp_path)
    with pytest.raises(error, match=message):
        _set(model, **changes)
    assert model.recirculating_column is None


def test_setup_rate_name_not_in_database_raises(tmp_path):
    """Same rule as the grid: a rate is named after a phase or an element of the database."""
    model = _model(tmp_path)
    _set(model, kinetics=pd.DataFrame({"rate": ["Fe_oxidation"], "m0": [1.0]}))
    with pytest.raises(ValueError, match="Recirculating column rate 'Fe_oxidation' is not in the database"):
        model.initialize()


def _inlet_stress(solutions, name="WEL-1"):
    stress = ChemStress(name)
    stress.set_spd(solutions)
    return stress


def test_inlet_chem_stress_with_another_solution_raises(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    with pytest.raises(ValueError, match="inlet 'wel-1' starts with solution 1 but the reservoir starts "
                                         "with solution 2; they must be the same"):
        model.set_chem_stress(_inlet_stress([1]))


def test_inlet_chem_stress_per_period_with_another_solution_raises(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    with pytest.raises(ValueError, match="starts with solution 1 but the reservoir"):
        model.set_chem_stress(_inlet_stress({0: [2], 1: [1]}))


def test_inlet_chem_stress_with_the_reservoir_solution_passes(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    model.set_chem_stress(_inlet_stress([2]))
    assert len(model.components) == len(getattr(model, "WEL-1").data[0])


def test_other_chem_stress_is_not_checked(tmp_path):
    model = _model(tmp_path)
    _set(model)
    model.initialize()
    model.set_chem_stress(_inlet_stress([1], name="wel-2"))


# ---------------------------------------------------------------- run side, mocked MODFLOW 6
COMPONENTS = ["H", "O", "Charge", "Cl"]
OFFSET = 5.0


class _Chemistry:
    """Stands in for ReservoirChemistry: adds 1 mol/L of Cl and records what it was given."""

    def __init__(self, components=COMPONENTS, moles=None):
        self.components = list(components)
        self.given = []
        self.times = []
        self.volumes = []
        self.ends = []
        self.moles = {} if moles is None else moles

    def start_concentrations(self):
        return np.array([110.0, 55.0, 0.0, 0.002])  # mol/L, no offset

    def react(self, conc, where="", dt=0.0, volume=None, time=None):
        self.given.append(np.array(conc))
        self.times.append(dt)
        self.volumes.append(volume)
        self.ends.append(time)
        reacted = np.array(conc)
        reacted[self.components.index("Cl")] += 1.0
        return reacted

    def output_columns(self):
        return ["solution_ph", "solution_pe"]

    def selected_output(self):
        return {"solution_ph": 5.6, "solution_pe": 15.0}

    def kinetic_moles(self):
        return dict(self.moles)


def _memory():
    """MODFLOW 6 memory of a 4-cell column: WEL-1 in cell 1, CHD-1 in cells 3 and 4."""
    return {
        "GWF/WEL-1/PACKAGE_TYPE": np.array(["WEL"]),
        "GWF/CHD-1/PACKAGE_TYPE": np.array(["CHD"]),
        "GWF/RCH-1/PACKAGE_TYPE": np.array(["RCH"]),
        # aux columns are not in component order on purpose
        "GWF/WEL-1/AUXNAME_CST": np.array(["CL", "TRACER", "H", "O", "CHARGE"]),
        "GWF/WEL-1/AUXVAR_IDM": np.zeros((1, 5)),
        "GWF/WEL-1/NBOUND": np.array([1]),
        "GWF/WEL-1/SIMVALS": np.array([1.0e-4]),
        "GWF/CHD-1/NBOUND": np.array([2]),
        "GWF/CHD-1/SIMVALS": np.array([-0.25e-4, -0.75e-4]),
        "GWF/CHD-1/NODELIST": np.array([3, 4]),
        "GWT_H/X": np.array([1.0, 2.0, 3.0, 4.0]),
        "GWT_O/X": np.array([10.0, 20.0, 30.0, 40.0]),
        "GWT_CHARGE/X": np.full(4, OFFSET),
        "GWT_CL/X": np.array([0.0, 0.0, 8.0, 4.0]),
    }


def _column(memory=None, version="6.8.2", chemistry=None, wd=None, **settings):
    """RecirculatingColumn on a mocked Mf6RTM, with a stand-in for the reservoir chemistry."""
    memory = _memory() if memory is None else memory
    mock = MagicMock()
    mock.wd = tempfile.mkdtemp() if wd is None else wd
    mock.ctime = 10.0
    mock.time_conversion = 1.0 / 86400.0  # days, as MODFLOW 6 is set
    mock.charge_offset = OFFSET
    mock.component_model_dict = {c: f"gwt_{c.lower()}" for c in COMPONENTS}
    mock.phreeqcbmi.components = list(COMPONENTS)
    mock.config.reactive = {"timing": "all"}
    mock.mf6api.get_version.return_value = version
    mock.mf6api.kper, mock.mf6api.kstp = 1, 12
    gwf = MagicMock()
    gwf.model_type = "gwf6"
    mock.mf6api.sim.model_names = ["gwf"]
    mock.mf6api.sim.get_model.return_value = gwf

    def get_value(address):
        if address not in memory:
            raise RuntimeError(f"no variable {address}")
        return np.array(memory[address])

    mock.mf6api.get_value.side_effect = get_value
    mock.mf6api.set_value.side_effect = lambda address, value: memory.__setitem__(address, np.array(value))
    values = dict(inlet="wel-1", outlet="chd-1", volume=1.0e-3, solution=2, phases_block=1)
    values.update(settings)
    column = RecirculatingColumn(mock, values)
    column._build_chemistry = lambda: chemistry if chemistry is not None else _Chemistry()
    column.memory = memory
    return column


def _aux(column):
    """The inlet's concentration columns by name."""
    names = [str(n) for n in column.memory["GWF/WEL-1/AUXNAME_CST"]]
    return dict(zip(names, column.memory["GWF/WEL-1/AUXVAR_IDM"][0]))


def test_prepare_starts_with_the_typed_volume_and_solution():
    column = _column()
    column.prepare()
    assert column.volume == pytest.approx(1.0e-3)
    # mol/m3, with the charge offset
    assert column.conc == pytest.approx([110.0e3, 55.0e3, OFFSET, 2.0])


@pytest.mark.parametrize("settings, message", [
    (dict(inlet="wel-9"), "inlet 'wel-9' not found in the running flow model"),
    (dict(outlet="chd-9"), "outlet 'chd-9' not found in the running flow model"),
    (dict(inlet="chd-1", outlet="wel-1"), "inlet 'chd-1' is a CHD package; the inlet must be a WEL package"),
    (dict(outlet="rch-1"), "outlet 'rch-1' is a RCH package; the outlet must be CHD, GHB, DRN or WEL"),
])
def test_prepare_checks_the_packages(settings, message):
    with pytest.raises(ValueError, match=message):
        _column(**settings).prepare()


def test_prepare_needs_a_column_per_component():
    memory = _memory()
    memory["GWF/WEL-1/AUXNAME_CST"] = np.array(["H", "O"])
    memory["GWF/WEL-1/AUXVAR_IDM"] = np.zeros((1, 2))
    with pytest.raises(ValueError, match=r"inlet 'wel-1' has no concentration column for \['Charge', 'Cl'\]"):
        _column(memory).prepare()


def test_prepare_needs_a_recent_modflow():
    with pytest.raises(RuntimeError, match="needs MODFLOW 6 6.7.0 or later, found 6.6.0"):
        _column(version="6.6.0").prepare()
    _column(version="6.9.0.dev0").prepare()


def test_prepare_needs_the_grid_components():
    with pytest.raises(ValueError, match="reservoir and grid components differ"):
        _column(chemistry=_Chemistry(["H", "O", "Charge", "Cl", "C"])).prepare()


def test_prepare_stops_when_the_reservoir_charge_is_not_positive():
    """Without an offset the stand-in start water has a charge of 0."""
    column = _column()
    column.mf6rtm.charge_offset = 0.0
    with pytest.raises(ValueError, match=r"charge of the reservoir is not positive \(0 mol/m3\).*set_charge_offset"):
        column.prepare()


def test_prepare_stops_when_a_column_cell_has_a_negative_charge():
    memory = _memory()
    memory["GWT_CHARGE/X"] = np.array([OFFSET, OFFSET, -1.4e-6, OFFSET])
    with pytest.raises(ValueError, match=r"charge of the column is not positive \(-1.4e-06 mol/m3\)"):
        _column(memory).prepare()


def test_step_stops_when_the_outlet_charge_turns_negative():
    column = _column()
    column.prepare()
    column.memory["GWT_CHARGE/X"] = np.array([OFFSET, OFFSET, -2.0, -2.0])
    column.start_step()
    with pytest.raises(ValueError, match=r"charge of the outlet water is not positive \(-2 mol/m3\) at step 12 \(period 1\)"):
        column.read_step(1.0)


def test_step_stops_when_the_reservoir_charge_turns_negative():
    class Sour(_Chemistry):
        def react(self, conc, where="", dt=0.0, volume=None, time=None):
            reacted = np.array(conc)
            reacted[self.components.index("Charge")] = -1.0  # mol/L, far below the offset
            return reacted

    column = _column(chemistry=Sour())
    column.prepare()
    column.start_step()
    column.read_step(1.0)
    with pytest.raises(ValueError, match=r"charge of the reservoir is not positive .* at step 12 \(period 1\)"):
        column.end_step()


def test_start_step_writes_the_reservoir_water_to_the_inlet():
    column = _column()
    column.prepare()
    column.start_step()
    assert _aux(column) == pytest.approx({"CL": 2.0, "TRACER": 0.0, "H": 110.0e3, "O": 55.0e3, "CHARGE": OFFSET})


def test_start_step_leaves_other_columns_alone():
    column = _column()
    column.memory["GWF/WEL-1/AUXVAR_IDM"][0, 1] = 7.0
    column.prepare()
    column.start_step()
    assert _aux(column)["TRACER"] == 7.0


def _one_step(column, dt=1.0):
    column.start_step()
    column.read_step(dt)
    column.end_step()


def test_step_mixes_reacts_and_keeps_the_result():
    chemistry = _Chemistry()
    column = _column(chemistry=chemistry)
    column.prepare()
    _one_step(column)
    # outlet Cl, flow-weighted over the two cells: (0.25 * 8 + 0.75 * 4) = 5 mol/m3
    mixed_cl = (1.0e-3 * 2.0 + 1.0e-4 * 5.0 - 1.0e-4 * 2.0) / 1.0e-3
    assert column.volume == pytest.approx(1.0e-3)
    # the chemistry gets mol/L without the offset
    assert chemistry.given[0] == pytest.approx([110.0 + 1.0e-4 * (3.75 - 110.0e3) / 1.0, 55.0 + 1.0e-4 * (37.5 - 55.0e3) / 1.0,
                                                0.0, mixed_cl / 1000.0])
    # and adds 1 mol/L of Cl, which is 1000 mol/m3
    assert column.conc[3] == pytest.approx(mixed_cl + 1000.0)
    assert column.conc[2] == pytest.approx(OFFSET)


def test_reservoir_reacts_over_the_reaction_time_in_seconds_at_its_new_volume():
    memory = _memory()
    memory["GWF/WEL-1/SIMVALS"] = np.array([0.5e-4])  # half of what leaves the column
    chemistry = _Chemistry()
    column = _column(memory=memory, chemistry=chemistry)
    column.prepare()
    column.start_step()
    column.read_step(1.0)
    column.end_step(react=True, dt_react=3.0)  # two skipped steps and this one
    assert chemistry.times == pytest.approx([3.0 * 86400.0])
    assert chemistry.ends == pytest.approx([11.0 * 86400.0])  # the step starts at day 10 and lasts 1 day
    assert chemistry.volumes == pytest.approx([1.05e-3])


def test_step_that_does_not_react_only_mixes():
    """On steps where the grid does not react, the reservoir is not handed to PHREEQC."""
    chemistry = _Chemistry()
    column = _column(chemistry=chemistry)
    column.prepare()
    column.start_step()
    column.read_step(1.0)
    column.end_step(react=False)
    mixed_cl = (1.0e-3 * 2.0 + 1.0e-4 * 5.0 - 1.0e-4 * 2.0) / 1.0e-3
    assert chemistry.given == []
    assert column.conc[3] == pytest.approx(mixed_cl, rel=1e-14)
    assert column.last_budget["reaction"] == pytest.approx(np.zeros(4), abs=0.0)


def test_step_budget_closes():
    column = _column()
    column.prepare()
    stored_before = column.volume * (column.conc - np.array([0.0, 0.0, OFFSET, 0.0]))  # real charge, no offset
    _one_step(column)
    row = column.last_budget
    assert row["stored"] == pytest.approx(stored_before + row["from_column"] - row["to_column"] + row["reaction"])
    assert row["reaction"][3] == pytest.approx(1.0e-3 * 1000.0)


class _Loss(_Chemistry):
    """Stands in for ReservoirChemistry with a rate that leaves half of the Cl in every call."""

    def react(self, conc, **arguments):
        reacted = super().react(conc, **arguments)
        reacted[self.components.index("Cl")] = 0.5 * conc[self.components.index("Cl")]
        return reacted


def _split_column(outlet_cl, chemistry, substeps, wd=None, returned=1.0):
    """A column whose outflow holds ``outlet_cl`` mol/m3 and loses a share ``1 - returned`` on the way."""
    memory = _memory()
    memory["GWT_CL/X"] = np.full(4, outlet_cl)
    memory["GWF/CHD-1/SIMVALS"] = returned * memory["GWF/CHD-1/SIMVALS"]
    column = _column(memory=memory, chemistry=chemistry, substeps=substeps, wd=wd)
    column.prepare()
    return column


def _react_one_step(column, dt=1.0):
    column.start_step()
    column.read_step(dt)
    column.end_step(react=True, dt_react=dt)


def test_substeps_split_the_water_the_time_the_volume_and_the_clock():
    chemistry = _Loss()
    column = _split_column(5.0, chemistry, substeps=4, returned=0.5)
    _react_one_step(column)
    assert chemistry.times == pytest.approx([0.25 * 86400.0] * 4)
    assert chemistry.ends == pytest.approx(np.array([10.25, 10.5, 10.75, 11.0]) * 86400.0)
    volumes = 1.0e-3 - 0.5e-4 * np.array([0.25, 0.5, 0.75, 1.0])
    assert chemistry.volumes == pytest.approx(volumes)
    # by hand: each part takes in Cl at 5, gives Cl at the start value of 2, then loses half
    volume, chloride = 1.0e-3, 2.0
    for new_volume in volumes:
        chloride = 0.5 * (volume * chloride + 0.25 * (0.5e-4 * 5.0 - 1.0e-4 * 2.0)) / new_volume
        volume = new_volume
    assert column.conc[3] == pytest.approx(chloride)
    assert column.volume == pytest.approx(volumes[-1])


def test_substeps_write_one_row_and_close_the_budget(tmp_path):
    column = _split_column(5.0, _Loss(), substeps=4, wd=tmp_path, returned=0.5)
    offset = np.array([0.0, 0.0, OFFSET, 0.0])
    before = column.volume * (column.conc - offset)
    _react_one_step(column)
    row = column.last_budget
    assert row["to_column"][3] == pytest.approx(1.0e-4 * 2.0)  # the whole step, not one part
    assert row["from_column"][3] == pytest.approx(0.5e-4 * 5.0)
    assert row["stored"] == pytest.approx(column.volume * (column.conc - offset))
    assert row["stored"] == pytest.approx(before + row["from_column"] - row["to_column"] + row["reaction"])
    sout, ledger = _files(tmp_path)
    assert sout["time_d"].tolist() == [11.0]
    assert len(ledger) == len(COMPONENTS)


def test_substeps_stop_when_a_part_would_go_below_zero():
    """The column has taken Cl at the start value; with none coming back the 7th part has too little left."""
    column = _split_column(0.0, _Loss(), substeps=10)
    with pytest.raises(ValueError, match=r"Cl in the reservoir would go below zero .* at step 12 \(period 1\), "
                                         r"part 7 of 10.*Use shorter MODFLOW 6 time steps"):
        _react_one_step(column)


def test_one_substep_does_not_stop_on_the_same_loss():
    column = _split_column(0.0, _Loss(), substeps=1)
    _react_one_step(column)
    assert column.conc[3] == pytest.approx(0.5 * 0.9 * 2.0)


def test_substeps_accept_a_small_negative_value_from_transport():
    """MODFLOW 6 can hand over a slightly negative concentration; the split did not cause it."""
    chemistry = _Loss()
    chemistry.start_concentrations = lambda: np.array([110.0, 55.0, 0.0, 0.0])
    column = _split_column(-1.0e-4, chemistry, substeps=4)
    _react_one_step(column)
    assert column.conc[3] < 0.0


def test_substeps_leave_the_charge_out_of_the_check():
    """The real charge may be negative; only the charge with the offset must stay positive."""
    chemistry = _Loss()
    chemistry.start_concentrations = lambda: np.array([110.0, 55.0, -0.001, 0.002])
    column = _split_column(5.0, chemistry, substeps=4)
    _react_one_step(column)
    assert column.conc[2] < OFFSET


def test_substeps_keep_the_rule_that_a_step_must_not_empty_the_reservoir():
    column = _split_column(5.0, _Loss(), substeps=10)
    with pytest.raises(ValueError, match="would run empty.*Use steps of 10 or shorter"):
        _react_one_step(column, dt=15.0)


def test_substeps_in_a_step_that_does_not_react_only_mix():
    chemistry = _Loss()
    column = _split_column(5.0, chemistry, substeps=4)
    column.start_step()
    column.read_step(1.0)
    column.end_step(react=False)
    assert chemistry.given == []
    assert column.conc[3] == pytest.approx(2.3)


def test_prepare_stops_when_substeps_meet_skipped_reaction_steps():
    """For a mf6rtm.toml edited by hand, which the setup check does not see."""
    column = _column(substeps=10)
    column.mf6rtm.config.reactive = {"timing": "user"}
    with pytest.raises(ValueError, match="substeps above 1 needs reactions at every time step"):
        column.prepare()


def test_prepare_stops_at_a_substeps_value_below_one():
    with pytest.raises(ValueError, match="substeps must be a whole number of 1 or more, got 0"):
        _column(substeps=0).prepare()


def test_outlet_is_read_before_the_grid_reactions_write_back():
    column = _column()
    column.prepare()
    column.start_step()
    column.read_step(1.0)
    column.memory["GWT_CL/X"] = np.full(4, 99.0)  # the grid write-back
    column.end_step()
    assert column.last_budget["from_column"][3] == pytest.approx(1.0e-4 * 5.0)


def test_unequal_flows_change_the_volume():
    column = _column()
    column.memory["GWF/WEL-1/SIMVALS"] = np.array([0.9e-4])
    column.prepare()
    _one_step(column)
    assert column.volume == pytest.approx(1.01e-3)


def test_next_step_injects_what_the_reservoir_held():
    column = _column()
    column.prepare()
    _one_step(column)
    after_one = column.conc.copy()
    column.start_step()
    assert _aux(column)["CL"] == pytest.approx(after_one[3])
    column.read_step(1.0)
    column.end_step()
    assert column.last_budget["to_column"][3] == pytest.approx(1.0e-4 * after_one[3])


@pytest.mark.parametrize("change, message", [
    ({"GWF/WEL-1/NBOUND": np.array([2])}, r"inlet 'wel-1' has 2 wells at step 12 \(period 1\); one inlet well is supported"),
    ({"GWF/WEL-1/SIMVALS": np.array([-0.1])}, r"inlet 'wel-1' does not inject at step 12 \(period 1\) \(rate -0.1\)"),
    ({"GWF/CHD-1/SIMVALS": np.array([-1.0e-4, 0.2e-4])}, r"outlet 'chd-1' has inflow at step 12 \(period 1\); all its cells must take water out"),
])
def test_read_step_checks_the_flows(change, message):
    column = _column()
    column.prepare()
    column.memory.update(change)
    column.start_step()
    with pytest.raises(ValueError, match=message):
        column.read_step(1.0)


def test_step_too_long_names_the_step():
    column = _column()
    column.prepare()
    column.start_step()
    column.read_step(15.0)
    with pytest.raises(ValueError, match=r"would run empty at step 12 \(period 1\)"):
        column.end_step()


# ---------------------------------------------------------------- output files
def _files(tmp_path):
    return (pd.read_csv(tmp_path / "sout_recirculating_column.csv"),
            pd.read_csv(tmp_path / "recirculating_column_budget.csv"))


def test_prepare_writes_the_headers_of_both_files(tmp_path):
    (tmp_path / "sout_recirculating_column.csv").write_text("left over from an earlier run\n1\n")
    column = _column(wd=tmp_path)
    column.prepare()
    sout, ledger = _files(tmp_path)
    assert list(sout.columns) == ["time_d", "solution_ph", "solution_pe"] and len(sout) == 0
    assert list(ledger.columns) == ["time_d", "component", "volume", "from_column", "to_column", "reaction", "stored"]
    assert len(ledger) == 0


def test_a_step_adds_one_output_row_and_one_budget_row_per_component(tmp_path):
    column = _column(wd=tmp_path)
    column.prepare()
    _one_step(column, dt=2.0)
    sout, ledger = _files(tmp_path)
    # the step runs from time 10 to 12
    assert sout.to_dict("records") == [{"time_d": 12.0, "solution_ph": 5.6, "solution_pe": 15.0}]
    assert list(ledger["component"]) == COMPONENTS
    assert (ledger["time_d"] == 12.0).all() and ledger["volume"].tolist() == pytest.approx([column.volume] * 4)
    chloride = ledger[ledger["component"] == "Cl"].iloc[0]
    assert chloride["from_column"] == pytest.approx(1.0e-4 * 2.0 * 5.0)
    assert chloride["stored"] == pytest.approx(column.volume * column.conc[3])


def test_output_has_a_column_with_the_moles_of_each_rate(tmp_path):
    """The rate names are not mistaken for the time column."""
    column = _column(wd=tmp_path, chemistry=_Chemistry(moles={"Calcite": 0.25, "Sometimes": 0.5}))
    column.prepare()
    assert list(_files(tmp_path)[0].columns) == [
        "time_d", "solution_ph", "solution_pe", "kinetic_moles_Calcite", "kinetic_moles_Sometimes"]
    _one_step(column, dt=2.0)
    assert _files(tmp_path)[0].iloc[0].tolist() == [12.0, 5.6, 15.0, 0.25, 0.5]


def test_reservoir_chemistry_gets_the_rates_and_the_start_volume(tmp_path):
    """The kinetics_block of mf6rtm.toml must reach PHREEQC."""
    _reservoir_with_rates(tmp_path, "1e-9*TIME", m0=0.5)
    column = _column(wd=tmp_path, volume=2.0e-3, phases_block=None, kinetics_block=4)
    column.mf6rtm.phreeqcbmi.GetDatabaseFileName.return_value = str(DATABASE)
    column.components = COMPONENTS
    chemistry = RecirculatingColumn._build_chemistry(column)
    assert chemistry.kinetic_moles() == {"CO2(g)": pytest.approx(1.0)}  # 0.5 mol/L in 2 L


def test_budget_file_holds_the_charge_without_the_offset(tmp_path):
    column = _column(wd=tmp_path)
    column.prepare()
    _one_step(column)
    _, ledger = _files(tmp_path)
    charge = ledger[ledger["component"] == "Charge"].iloc[0]
    assert charge[["from_column", "to_column", "reaction", "stored"]].tolist() == pytest.approx([0.0] * 4, abs=1e-12)


def test_a_step_that_does_not_react_adds_budget_rows_only(tmp_path):
    column = _column(wd=tmp_path)
    column.prepare()
    column.start_step()
    column.read_step(1.0)
    column.end_step(react=False)
    sout, ledger = _files(tmp_path)
    assert len(sout) == 0 and len(ledger) == 4
    assert ledger["reaction"].tolist() == [0.0] * 4


def test_grid_output_settings_are_read_from_the_grid_yaml(tmp_path):
    (tmp_path / "mf6rtm.yaml").write_text(
        "- key: SetGridCellCount\n  count: 4\n"
        "- key: AddOutputVars\n  option: SolutionProperties\n  definition: 'true'\n"
        "- key: AddOutputVars\n  option: EquilibriumPhases\n  definition: 'true'\n")
    column = _column(wd=tmp_path)
    assert column._grid_output_vars() == [("SolutionProperties", "true"), ("EquilibriumPhases", "true")]


# ---------------------------------------------------------------- solver hooks
def test_solver_prepares_the_recirculating_column():
    mock = MagicMock()
    mock.selected_output._check_sout_exist.return_value = False
    Mf6RTM._prepare_to_solve(mock)
    mock.recirculating_column.prepare.assert_called_once()


def test_solver_without_the_section_does_nothing_new():
    mock = MagicMock()
    mock.recirculating_column = None
    mock.selected_output._check_sout_exist.return_value = False
    Mf6RTM._prepare_to_solve(mock)  # must not fail


def _solver_calls(reactive_step):
    """Run one step of Mf6RTM.solve on a mock and return the order of the calls."""
    calls = []
    mock = MagicMock()
    mock.selected_output.output_format = "csv"
    mock.min_concentration = None
    mock.ddmt = None
    mock.ml_output = False
    mock.selected_output.get_selected_output_on = False
    mock._set_ctime.side_effect = [0.0, 1.0]
    mock._set_etime.return_value = 1.0
    mock._set_time_step.return_value = 1.0
    mock.is_reactive_tstep.return_value = reactive_step
    mock._transfer_array_to_phreeqcrm.return_value = (None, None)
    mock.phreeqcbmi.GetKineticReactionsCount.return_value = 1
    mock.nxyz = 4
    mock.no_react_idx = None
    mock.mf6api.prepare_time_step.side_effect = lambda *_: calls.append("prepare_time_step")
    mock.mf6api._solve_gwt.side_effect = lambda: calls.append("transport")
    mock.phreeqcbmi._solve_phreeqcrm.side_effect = lambda *_, **__: calls.append("grid reactions")
    mock._transfer_array_to_mf6.side_effect = lambda: calls.append("grid write-back")
    mock.mf6api.finalize_time_step.side_effect = lambda: calls.append("finalize_time_step")
    mock.recirculating_column.start_step.side_effect = lambda: calls.append("start_step")
    mock.recirculating_column.read_step.side_effect = lambda dt: calls.append("read_step")
    mock.recirculating_column.end_step.side_effect = lambda react, dt_react: calls.append(
        f"end_step react={react} dt_react={dt_react}")
    Mf6RTM.solve(mock)
    return calls


def test_solver_calls_the_hooks_in_order():
    """Write the inlet after the step starts, read the outlet before the grid reacts, mix before the step ends."""
    assert _solver_calls(reactive_step=True) == [
        "prepare_time_step", "start_step", "transport", "read_step", "grid reactions",
        "grid write-back", "end_step react=True dt_react=1.0", "finalize_time_step"]


def test_solver_reservoir_reacts_only_when_the_grid_does():
    assert _solver_calls(reactive_step=False) == [
        "prepare_time_step", "start_step", "transport", "read_step", "end_step react=False dt_react=1.0",
        "finalize_time_step"]
