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
  Without ``phases`` the reservoir only mixes.
- The inlet well needs a ``ChemStress`` with the reservoir's solution, so that
  it carries one concentration column per component.
- The flow packages are checked when the run starts.

What happens in a time step
---------------------------

1. MODFLOW 6 starts the step and mf6rtm writes the reservoir water to the inlet
   well.
2. Transport is solved.
3. mf6rtm reads the outlet flow and concentrations, and what was injected.
4. The grid cells react.
5. The reservoir takes in the outflow, gives up what was injected and, on the
   steps where the grid cells react, is brought to equilibrium with its phases.
   Every such step starts with the full amount of each phase, so the air never
   runs out and no solid builds up.

The reservoir volume follows the two flows: it grows when more water leaves the
column than is injected, and shrinks the other way.

Output
------

- ``sout_recirculating_column.csv``: the selected output of the reservoir, with
  the columns of ``sout.csv`` without the cell columns. One row per step in
  which the reservoir reacted.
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
- The reservoir only gains and loses water through the outlet and the inlet:
  no evaporation and no sampling volume.
- The phases reach equilibrium at once. There is no slow gas exchange and no
  kinetics in the reservoir.
- The reservoir temperature is that of its start solution.
- An outlet that is an extraction well must not sit in a constant-head cell:
  MODFLOW 6 ignores a well there.
- PHREEQC returns the reservoir water with totals changed by a few parts per
  billion each step. In a long closed loop this shows as a small creep in
  total mass, booked under ``reaction`` in the budget file.
- Needs MODFLOW 6 6.7.0 or later.
