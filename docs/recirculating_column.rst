Recirculating column (experimental)
===================================

``Mup3d.set_recirculating_column`` is for one kind of laboratory set-up: a column
whose outflow passes through a well-mixed reservoir and is pumped back in at the
inlet. mf6rtm keeps the reservoir itself. MODFLOW 6 only sees an inlet well and
an outlet boundary.

It is experimental and narrow on purpose: one reservoir, one inlet well, one
outlet boundary. Its inputs may change. For field models with lakes and wells,
the MODFLOW 6 mover is the route, once mf6rtm supports it (see
:doc:`supported_features`).

Setting it up
-------------

.. code-block:: python

    air = pd.DataFrame({
        "phase": ["O2(g)", "CO2(g)"],
        "si":    [-0.68,   -3.4],     # log10 of the partial pressure in atm
        "m0":    [10.0,    10.0],
    })
    model.set_charge_offset(1.0)
    model.set_recirculating_column(
        inlet="wel",        # WEL package that injects the reservoir water
        outlet="chd",       # CHD, GHB, DRN or WEL package where water leaves
        volume=0.001,       # m3 at the start
        solution=2,         # the reservoir starts as this solution
        phases=air,         # optional
    )
    model.initialize()

    inlet = mup3d.ChemStress("wel")
    inlet.set_spd([2])      # the same solution as the reservoir
    model.set_chem_stress(inlet)
    ...
    model.run(charge_offset=1.0)

- Call it before ``initialize()``. The phases are written to ``phinp.dat`` as
  their own ``EQUILIBRIUM_PHASES`` block, so the grid cells do not get them. An
  element that only these phases hold, such as carbon from ``CO2(g)``, becomes
  a component of the whole model.
- ``phases`` has the columns of ``EquilibriumPhases`` without ``block``. A
  mineral that may only form gets ``constraint`` set to ``precipitate_only``.
  Without ``phases`` and rates the reservoir only mixes.
- The inlet well needs a ``ChemStress`` with the reservoir's solution, so that
  it carries one concentration column per component.
- The flow packages are checked when the run starts.

Rates in the reservoir
----------------------

The reservoir can also react at a rate, for example when gas exchange with air
is slow. Give the reactants in a table, and the ``RATES`` block in the postfix
file (or in the database):

.. code-block:: python

    rates = """RATES
    CO2(g)
    -start
    10 at_air = 10^(LK_PHASE("CO2(g)") - 3.4)
    20 k = PARM(1) / CALC_VALUE("reservoir_volume")   # per day
    30 SAVE k / 86400 * (at_air - MOL("CO2")) * TOT("water") * TIME
    -end
    END
    """
    Path("rates.phqr").write_text(rates)
    model.set_postfix("rates.phqr")

    exchange = pd.DataFrame({
        "rate":    ["CO2(g)"],
        "m0":      [10.0],       # mol per litre of reservoir water at the start
        "formula": ["CO2 1"],
        "parm1":   [0.0002],     # m3/day exchanged with air
    })
    model.set_recirculating_column(
        inlet="wel", outlet="chd", volume=0.001, solution=2,
        kinetics=exchange,
        substeps=10,             # optional, see below
    )

- ``kinetics`` has the columns of ``KineticPhases`` without ``block``. As in the
  grid, a rate is named after a phase or an element of the database.
- ``kinetics_settings`` is an optional table with one row, for the settings of
  ``KineticPhases``, such as ``cvode``.
- The moles of a reactant carry over from step to step. They are not refilled to
  ``m0``, so a supply can run out, and the rate then stops. For exchange with
  air, set ``m0`` large.
- PHREEQC reacts one litre of reservoir water. A rate written per kg of water, as
  above with ``TOT("water")``, stays right when the volume changes.
- A rate that depends on the size of the reservoir, such as exchange through a
  fixed water surface, can read the current volume in m3 with
  ``CALC_VALUE("reservoir_volume")``.
- Do not give the same gas in ``phases`` and in ``kinetics``: the phase reaches
  equilibrium at once and hides the rate.

What happens in a time step
---------------------------

1. MODFLOW 6 starts the step and mf6rtm writes the reservoir water to the inlet
   well.
2. Transport is solved.
3. mf6rtm reads the outlet flow and concentrations, and what was injected.
4. The grid cells react.
5. The reservoir takes in the outflow, gives up what was injected and, on the
   steps where the grid cells react, is brought to equilibrium with its phases
   and runs its rates over the time since the last reaction. Every such step
   starts with the full amount of each phase, so the air never runs out and no
   solid builds up from ``phases``. The moles of the rates carry over.

With ``substeps`` above 1, item 5 is split into that many equal parts. Each part
takes in its share of the outflow, gives up its share of the injected water and
then reacts for its share of the time. The column still gets one inlet
concentration per MODFLOW 6 step, and the output still has one row per step.

The reservoir volume follows the two flows: it grows when more water leaves the
column than is injected, and shrinks the other way.

Output
------

- ``sout_recirculating_column.csv``: the selected output of the reservoir, with
  the columns of ``sout.csv`` without the cell columns, and one column
  ``kinetic_moles_<rate>`` per rate with the total moles left in the reservoir.
  One row per step in which the reservoir reacted.
- ``recirculating_column_budget.csv``: one row per step and component, in
  moles: ``from_column``, ``to_column``, ``reaction``, ``stored``, and the
  reservoir ``volume`` in m3. The reservoir is not in MODFLOW 6's budget; this
  file is the record.

Limits
------

- **Keep the charge positive.** MODFLOW 6 takes no solute out at an outlet
  where the concentration is negative. mf6rtm's charge component is often
  slightly negative, and in a closed loop that comes back through the reservoir
  and grows. Set a charge offset (``set_charge_offset`` at setup and
  ``charge_offset`` at run). The run stops with a message when the charge is
  not positive.
- **Step size.** The inlet sees the reservoir one step late. A step must not
  inject more water than the reservoir holds (the run stops if it does), and
  steps near a tenth of that are the advice. In a test column, halving a step
  of a fifth of the reservoir's turnover time changed the reservoir by less
  than 1%.
- **Step size with fast rates.** Each step mixes first and then reacts, so the
  step must also be short compared with the rate. The table shows the error of
  the steady concentration in a 6.6 L reservoir with 4.5 L/day through it:

  =========================  ============  =============  ===============
  Rate in the reservoir      0.1 day step  0.01 day step  0.1 day step,
                                                          ``substeps=10``
  =========================  ============  =============  ===============
  Loss at 1 per day          3.0% low      0.3% low       0.3% low
  Loss at 10 per day         40% low       4.6% low       4.6% low
  Gas entry at 1.5 per day   2.3% high     0.2% high      0.2% high
  =========================  ============  =============  ===============

  ``substeps`` above 1 needs reactions at every time step
  (``reactive_timing="all"``).
- **Very fast losses with** ``substeps``. The column has already taken its water at
  the concentration of the start of the step. If a rate uses up a component so
  fast that a later part would go below zero, the run stops with a message. Use
  shorter MODFLOW 6 steps. This check only sees the components mf6rtm carries.
  Dissolved O2 is not one of them: by default it is part of total O, with the
  water, so the run does not stop when O2 is used up too fast.
- **Rates that switch at a set time.** Use ``TOTAL_TIME``, in seconds since the
  start of the run; ``SIM_TIME`` does not follow the run. Let the switch fall at
  the end of a step, or of a part with ``substeps``, and set the limit 1 second
  earlier. PHREEQC may read the time only at the start of a part, so a limit
  exactly at the end can let the rate run one part too long.
- The reservoir only gains and loses water through the outlet and the inlet:
  no evaporation and no sampling volume.
- The phases reach equilibrium at once. Use a rate for slow gas exchange.
- The reservoir temperature is that of its start solution.
- An outlet that is an extraction well must not sit in a constant-head cell:
  MODFLOW 6 ignores a well there.
- PHREEQC returns the reservoir water with totals changed by a few parts per
  billion each step. In a long closed loop this shows as a small creep in
  total mass, booked under ``reaction`` in the budget file.
- Needs MODFLOW 6 6.7.0 or later.
