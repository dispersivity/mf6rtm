import os
import shutil 
import pytest
import platform
import flopy
import pandas as pd
import numpy as np
from mf6rtm import utils, mup3d
from pathlib import Path

cwd = os.path.abspath(os.path.dirname(__file__))
dataws = os.path.join(cwd, "data")
databasews = os.path.join(cwd, "database")

bin_path = "bin"
exe_ext = ""
env_path = Path(os.environ.get("CONDA_PREFIX", None))
assert env_path is not None, (
    "autotest script must be run from the mf6rt environment"
)

if "linux" in platform.platform().lower():
    lib_ext = ".so"
elif "darwin" in platform.platform().lower() or "macos" in platform.platform().lower():
    lib_ext = ".dylib"
else:
    bin_path = "Scripts"
    lib_ext = ".dll"
    exe_ext = ".exe"

lib_name = env_path / f"{bin_path}/libmf6{lib_ext}"
src_path = env_path / f"{bin_path}"

def build_mf6_1d_injection_model(mup3d, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                 top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity, icelltype, hclose, 
                                 strt, rclose, relax, nouter, ninner, scheme="tvd"):

    #####################        GWF model           #####################
    gwfname = 'gwf'
    sim_ws = mup3d.wd
    sim = flopy.mf6.MFSimulation(sim_name=mup3d.name, sim_ws=sim_ws, exe_name='mf6')

    # Instantiating MODFLOW 6 time discretization
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=tdis_rc, time_units=time_units)

    # Instantiating MODFLOW 6 groundwater flow model
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=gwfname,
        save_flows=True,
        model_nam_file=f"{gwfname}.nam",
    )

    # Instantiating MODFLOW 6 solver for flow model
    imsgwf = flopy.mf6.ModflowIms(
        sim,
        complexity="complex",
        print_option="SUMMARY",
        outer_dvclose=hclose,
        outer_maximum=nouter,
        under_relaxation="NONE",
        inner_maximum=ninner,
        inner_dvclose=hclose,
        rcloserecord=rclose,
        linear_acceleration="CG",
        scaling_method="NONE",
        reordering_method="NONE",
        relaxation_factor=relax,
        filename=f"{gwfname}.ims",
    )
    sim.register_ims_package(imsgwf, [gwf.name])

    # Instantiating MODFLOW 6 discretization package
    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        length_units=length_units,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=np.ones((nlay, nrow, ncol), dtype=int),
        filename=f"{gwfname}.dis",
    )
    dis.set_all_data_external()

    # Instantiating MODFLOW 6 node-property flow package
    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        save_flows=True,
        save_saturation = True,
        icelltype=icelltype,
        k=k11,
        k33=k33,
        save_specific_discharge=True,
        filename=f"{gwfname}.npf",
    )
    npf.set_all_data_external()
    # sto = flopy.mf6.ModflowGwfsto(gwf, ss=1e-6, sy=0.25)

    # Instantiating MODFLOW 6 initial conditions package for flow model
    flopy.mf6.ModflowGwfic(gwf, strt=strt, filename=f"{gwfname}.ic")
    
    wel = flopy.mf6.ModflowGwfwel(
            gwf,
            stress_period_data=wel_spd,
            save_flows = True,
            auxiliary = mup3d.components,
            pname = 'wel',
            filename=f"{gwfname}.wel"
        )
    wel.set_all_data_external()

    # Instantiating MODFLOW 6 constant head package
    chd = flopy.mf6.ModflowGwfchd(
        gwf,
        maxbound=len(chdspd),
        stress_period_data=chdspd,
        # auxiliary=mup3d.components,
        save_flows=False,
        pname="CHD",
        filename=f"{gwfname}.chd",
    )
    chd.set_all_data_external()

    # Instantiating MODFLOW 6 output control package for flow model
    oc_gwf = flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{gwfname}.hds",
        budget_filerecord=f"{gwfname}.cbb",
        headprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 6, "GENERAL")],
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("HEAD", "LAST"), ("BUDGET", "LAST")],
    )
    
    #####################           GWT model          #####################
    for c in mup3d.components:
        print(f'Setting model for component: {c}')
        gwtname = c
        
        # Instantiating MODFLOW 6 groundwater transport package
        gwt = flopy.mf6.MFModel(
            sim,
            model_type="gwt6",
            modelname=gwtname,
            model_nam_file=f"{gwtname}.nam"
        )

        # create iterative model solution and register the gwt model with it
        print('--- Building IMS package ---')
        imsgwt = flopy.mf6.ModflowIms(
            sim,
            print_option="SUMMARY",
            outer_dvclose=hclose,
            outer_maximum=nouter,
            under_relaxation="NONE",
            inner_maximum=ninner,
            inner_dvclose=hclose,
            rcloserecord=rclose,
            linear_acceleration="BICGSTAB",
            scaling_method="NONE",
            reordering_method="NONE",
            relaxation_factor=relax,
            filename=f"{gwtname}.ims",
        )
        sim.register_ims_package(imsgwt, [gwt.name])

        print('--- Building DIS package ---')
        dis = gwf.dis

        # create grid object
        dis = flopy.mf6.ModflowGwtdis(
            gwt,
            length_units=length_units,
            nlay=nlay,
            nrow=nrow,
            ncol=ncol,
            delr=delr,
            delc=delc,
            top=top,
            botm=botm,
            idomain=np.ones((nlay, nrow, ncol), dtype=int),
            filename=f"{gwtname}.dis",
        )
        dis.set_all_data_external()

         
        ic = flopy.mf6.ModflowGwtic(gwt, strt=mup3d.sconc[c], filename=f"{gwtname}.ic")
        ic.set_all_data_external()
        
        # Instantiating MODFLOW 6 transport source-sink mixing package
        sourcerecarray = ['wel', 'aux', f'{c}']
        # sourcerecarray = [()]
        ssm = flopy.mf6.ModflowGwtssm(
            gwt, 
            sources=sourcerecarray, 
            save_flows=True,
            print_flows=True,

            filename=f"{gwtname}.ssm"
        )
        ssm.set_all_data_external()
        # Instantiating MODFLOW 6 transport adv package
        print('--- Building ADV package ---')
        adv = flopy.mf6.ModflowGwtadv(
            gwt,
            scheme=scheme,
        )

        # Instantiating MODFLOW 6 transport dispersion package
        alpha_l = np.ones(shape=(nlay, nrow, ncol))*dispersivity  # Longitudinal dispersivity ($m$)
        ath1 = np.ones(shape=(nlay, nrow, ncol))*dispersivity*0.1 # Transverse horizontal dispersivity ($m$)
        atv = np.ones(shape=(nlay, nrow, ncol))*dispersivity*0.1   # Transverse vertical dispersivity ($m$)

        print('--- Building DSP package ---')
        dsp = flopy.mf6.ModflowGwtdsp(
            gwt,
            xt3d_off=True,
            alh=alpha_l,
            ath1=ath1,
            atv = atv,
            # diffc = diffc,
            filename=f"{gwtname}.dsp",
        )
        dsp.set_all_data_external()

        # Instantiating MODFLOW 6 transport mass storage package (formerly "reaction" package in MT3DMS)
        print('--- Building MST package ---')

        first_order_decay = None

        mst = flopy.mf6.ModflowGwtmst(
            gwt,
            porosity=prsity,
            first_order_decay=first_order_decay,
            filename=f"{gwtname}.mst",
        )
        mst.set_all_data_external()

        print('--- Building OC package ---')

        # Instantiating MODFLOW 6 transport output control package
        oc_gwt = flopy.mf6.ModflowGwtoc(
            gwt,
            budget_filerecord=f"{gwtname}.cbb",
            concentration_filerecord=f"{gwtname}.ucn",
            concentrationprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 10, "GENERAL")
                                        ],
            saverecord=[("CONCENTRATION", "ALL"), 
                        ("BUDGET", "ALL")
                        ],
            printrecord=[("CONCENTRATION", "ALL"), 
                            ("BUDGET", "ALL")
                            ],
        )

        # Instantiating MODFLOW 6 flow-transport exchange mechanism
        flopy.mf6.ModflowGwfgwt(
            sim,
            exgtype="GWF6-GWT6",
            exgmnamea=gwfname,
            exgmnameb=gwtname,
            filename=f"{gwtname}.gwfgwt",
        )

    sim.write_simulation()
    # utils.prep_bins(sim_ws, src_path=src_path, get_only=['mf6', 'libmf6'], add_platform=False)

    return sim

def build_mf6_1d_transport_first_model(sim_ws, name, nper, tdis_rc, length_units, time_units,
                                       nlay, nrow, ncol, delr, delc, top, botm, wel_spd, chdspd,
                                       prsity, k11, k33, dispersivity, icelltype, strt,
                                       hclose, rclose, relax, nouter, ninner):
    """Build a transport-first sim for Mup3d.from_mf6: GWF + one tracer GWT.

    Same physics as ``build_mf6_1d_injection_model`` but the WEL carries a single
    ``tracer`` auxiliary and there is exactly one conservative tracer GWT (SSM
    sourcing that aux). ``from_mf6`` clones this GWT into one reactive GWT per
    PHREEQC component at ``write_simulation()``.
    """
    gwfname = 'gwf'
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=sim_ws, exe_name='mf6')
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=tdis_rc, time_units=time_units)

    gwf = flopy.mf6.ModflowGwf(sim, modelname=gwfname, save_flows=True,
                               model_nam_file=f"{gwfname}.nam")
    imsgwf = flopy.mf6.ModflowIms(
        sim, complexity="complex", print_option="SUMMARY", outer_dvclose=hclose,
        outer_maximum=nouter, under_relaxation="NONE", inner_maximum=ninner,
        inner_dvclose=hclose, rcloserecord=rclose, linear_acceleration="CG",
        scaling_method="NONE", reordering_method="NONE", relaxation_factor=relax,
        filename=f"{gwfname}.ims",
    )
    sim.register_ims_package(imsgwf, [gwf.name])

    flopy.mf6.ModflowGwfdis(
        gwf, length_units=length_units, nlay=nlay, nrow=nrow, ncol=ncol, delr=delr,
        delc=delc, top=top, botm=botm, idomain=np.ones((nlay, nrow, ncol), dtype=int),
        filename=f"{gwfname}.dis",
    )
    flopy.mf6.ModflowGwfnpf(
        gwf, save_flows=True, save_saturation=True, icelltype=icelltype, k=k11, k33=k33,
        save_specific_discharge=True, filename=f"{gwfname}.npf",
    )
    flopy.mf6.ModflowGwfic(gwf, strt=strt, filename=f"{gwfname}.ic")
    # single 'tracer' aux; from_mf6 strips it and writes one aux per component
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=wel_spd, save_flows=True, auxiliary=['tracer'],
        pname='wel', filename=f"{gwfname}.wel",
    )
    flopy.mf6.ModflowGwfchd(
        gwf, maxbound=len(chdspd), stress_period_data=chdspd, save_flows=False,
        pname="CHD", filename=f"{gwfname}.chd",
    )
    flopy.mf6.ModflowGwfoc(
        gwf, head_filerecord=f"{gwfname}.hds", budget_filerecord=f"{gwfname}.cbb",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )

    # one conservative tracer GWT used as the from_mf6 template
    gwtname = 'tracer'
    gwt = flopy.mf6.MFModel(sim, model_type="gwt6", modelname=gwtname,
                            model_nam_file=f"{gwtname}.nam")
    imsgwt = flopy.mf6.ModflowIms(
        sim, print_option="SUMMARY", outer_dvclose=hclose, outer_maximum=nouter,
        under_relaxation="NONE", inner_maximum=ninner, inner_dvclose=hclose,
        rcloserecord=rclose, linear_acceleration="BICGSTAB", scaling_method="NONE",
        reordering_method="NONE", relaxation_factor=relax, filename=f"{gwtname}.ims",
    )
    sim.register_ims_package(imsgwt, [gwt.name])
    flopy.mf6.ModflowGwtdis(
        gwt, length_units=length_units, nlay=nlay, nrow=nrow, ncol=ncol, delr=delr,
        delc=delc, top=top, botm=botm, idomain=np.ones((nlay, nrow, ncol), dtype=int),
        filename=f"{gwtname}.dis",
    )
    flopy.mf6.ModflowGwtic(gwt, strt=0.0, filename=f"{gwtname}.ic")
    flopy.mf6.ModflowGwtssm(gwt, sources=['wel', 'aux', 'tracer'], save_flows=True,
                            filename=f"{gwtname}.ssm")
    flopy.mf6.ModflowGwtadv(gwt, scheme="tvd")
    alpha_l = np.ones((nlay, nrow, ncol)) * dispersivity
    ath1 = np.ones((nlay, nrow, ncol)) * dispersivity * 0.1
    atv = np.ones((nlay, nrow, ncol)) * dispersivity * 0.1
    flopy.mf6.ModflowGwtdsp(gwt, xt3d_off=True, alh=alpha_l, ath1=ath1, atv=atv,
                            filename=f"{gwtname}.dsp")
    flopy.mf6.ModflowGwtmst(gwt, porosity=prsity, first_order_decay=None,
                            filename=f"{gwtname}.mst")
    flopy.mf6.ModflowGwtoc(
        gwt, budget_filerecord=f"{gwtname}.cbb", concentration_filerecord=f"{gwtname}.ucn",
        saverecord=[("CONCENTRATION", "ALL"), ("BUDGET", "ALL")],
    )
    flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea=gwfname,
                            exgmnameb=gwtname, filename=f"{gwtname}.gwfgwt")
    return sim

def build_mf6_2d_model(mup3d, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                 top, botm, chdspd, prsity, k11, k33, dispersivity, disp_tr_vert,icelltype, hclose,
                                 strt, rclose, relax, nouter, ninner):

    #####################        GWF model           #####################
    gwfname = 'gwf'
    sim_ws = mup3d.wd
    sim = flopy.mf6.MFSimulation(sim_name=mup3d.name, sim_ws=sim_ws, exe_name='mf6')

    # Instantiating MODFLOW 6 time discretization
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=tdis_rc, time_units=time_units)

    # Instantiating MODFLOW 6 groundwater flow model
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=gwfname,
        save_flows=True,
        model_nam_file=f"{gwfname}.nam",
    )

    # Instantiating MODFLOW 6 solver for flow model
    imsgwf = flopy.mf6.ModflowIms(
        sim,
        complexity="complex",
        print_option="SUMMARY",
        outer_dvclose=hclose,
        outer_maximum=nouter,
        under_relaxation="NONE",
        inner_maximum=ninner,
        inner_dvclose=hclose,
        rcloserecord=rclose,
        linear_acceleration="CG",
        scaling_method="NONE",
        reordering_method="NONE",
        relaxation_factor=relax,
        filename=f"{gwfname}.ims",
    )
    sim.register_ims_package(imsgwf, [gwf.name])

    # Instantiating MODFLOW 6 discretization package
    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        length_units=length_units,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=np.ones((nlay, nrow, ncol), dtype=int),
        filename=f"{gwfname}.dis",
    )
    dis.set_all_data_external()

    # Instantiating MODFLOW 6 node-property flow package
    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        save_flows=True,
        save_saturation = True,
        icelltype=icelltype,
        k=k11,
        k33=k33,
        save_specific_discharge=True,
        filename=f"{gwfname}.npf",
    )
    npf.set_all_data_external()
    # sto = flopy.mf6.ModflowGwfsto(gwf, ss=1e-6, sy=0.25)

    # Instantiating MODFLOW 6 initial conditions package for flow model
    flopy.mf6.ModflowGwfic(gwf, strt=strt, filename=f"{gwfname}.ic")

    # Instantiating MODFLOW 6 constant head package
    chd = flopy.mf6.ModflowGwfchd(
        gwf,
        maxbound=len(chdspd),
        stress_period_data=chdspd,
        auxiliary=mup3d.components,
        save_flows=False,
        pname="CHD",
        filename=f"{gwfname}.chd",
    )
    chd.set_all_data_external()

    # Instantiating MODFLOW 6 output control package for flow model
    oc_gwf = flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{gwfname}.hds",
        budget_filerecord=f"{gwfname}.cbb",
        headprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 6, "GENERAL")],
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("HEAD", "LAST"), ("BUDGET", "LAST")],
    )
    
    #####################           GWT model          #####################
    for c in mup3d.components:
        print(f'Setting model for component: {c}')
        gwtname = c
        
        # Instantiating MODFLOW 6 groundwater transport package
        gwt = flopy.mf6.MFModel(
            sim,
            model_type="gwt6",
            modelname=gwtname,
            model_nam_file=f"{gwtname}.nam"
        )

        # create iterative model solution and register the gwt model with it
        print('--- Building IMS package ---')
        imsgwt = flopy.mf6.ModflowIms(
            sim,
            print_option="SUMMARY",
            outer_dvclose=hclose,
            outer_maximum=nouter,
            under_relaxation="NONE",
            inner_maximum=ninner,
            inner_dvclose=hclose,
            rcloserecord=rclose,
            linear_acceleration="BICGSTAB",
            scaling_method="NONE",
            reordering_method="NONE",
            relaxation_factor=relax,
            filename=f"{gwtname}.ims",
        )
        sim.register_ims_package(imsgwt, [gwt.name])

        print('--- Building DIS package ---')
        dis = gwf.dis

        # create grid object
        dis = flopy.mf6.ModflowGwtdis(
            gwt,
            length_units=length_units,
            nlay=nlay,
            nrow=nrow,
            ncol=ncol,
            delr=delr,
            delc=delc,
            top=top,
            botm=botm,
            idomain=np.ones((nlay, nrow, ncol), dtype=int),
            filename=f"{gwtname}.dis",
        )
        dis.set_all_data_external()

         
        ic = flopy.mf6.ModflowGwtic(gwt, strt=mup3d.sconc[c], filename=f"{gwtname}.ic")
        ic.set_all_data_external()

        # cncspd = {0: [[(0, 0, col), conc] for col, conc in zip(range(ncol), model.sconc[c][0,0,:])]}
        cncspd = {0: [[(ly, 0, 0), mup3d.sconc[c][ly,0,0]] for ly in range(3,nlay)]}

        # print(cncspd)
        cnc = flopy.mf6.ModflowGwtcnc(gwt,
                                        # maxbound=len(cncspd),
                                        stress_period_data=cncspd,
                                        save_flows=True,
                                        print_flows = True,
                                        pname="CNC",
                                        filename=f"{gwtname}.cnc",
                                        )
        cnc.set_all_data_external()
        # Instantiating MODFLOW 6 transport source-sink mixing package
        sourcerecarray = ['chd', 'aux', f'{c}']
        # sourcerecarray = [()]
        ssm = flopy.mf6.ModflowGwtssm(
            gwt, 
            sources=sourcerecarray, 
            save_flows=True,
            print_flows=True,

            filename=f"{gwtname}.ssm"
        )
        ssm.set_all_data_external()
        # Instantiating MODFLOW 6 transport adv package
        print('--- Building ADV package ---')
        adv = flopy.mf6.ModflowGwtadv(
            gwt,
            scheme="tvd",
        )

        # Instantiating MODFLOW 6 transport dispersion package
        alpha_l = np.ones(shape=(nlay, nrow, ncol))*dispersivity  # Longitudinal dispersivity ($m$)
        ath1 = np.ones(shape=(nlay, nrow, ncol))*dispersivity  # Transverse horizontal dispersivity ($m$)
        atv = np.ones(shape=(nlay, nrow, ncol))*disp_tr_vert  # Transverse vertical dispersivity ($m$)

        print('--- Building DSP package ---')
        dsp = flopy.mf6.ModflowGwtdsp(
            gwt,
            xt3d_off=True,
            alh=alpha_l,
            ath1=ath1,
            atv = atv,
            # diffc = diffc,
            filename=f"{gwtname}.dsp",
        )
        dsp.set_all_data_external()

        # Instantiating MODFLOW 6 transport mass storage package (formerly "reaction" package in MT3DMS)
        print('--- Building MST package ---')

        first_order_decay = None

        mst = flopy.mf6.ModflowGwtmst(
            gwt,
            porosity=prsity,
            first_order_decay=first_order_decay,
            filename=f"{gwtname}.mst",
        )
        mst.set_all_data_external()

        print('--- Building OC package ---')

        # Instantiating MODFLOW 6 transport output control package
        oc_gwt = flopy.mf6.ModflowGwtoc(
            gwt,
            budget_filerecord=f"{gwtname}.cbb",
            concentration_filerecord=f"{gwtname}.ucn",
            concentrationprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 10, "GENERAL")
                                        ],
            saverecord=[("CONCENTRATION", "ALL"), 
                        ("BUDGET", "ALL")
                        ],
            printrecord=[("CONCENTRATION", "ALL"), 
                            ("BUDGET", "ALL")
                            ],
        )

        # Instantiating MODFLOW 6 flow-transport exchange mechanism
        flopy.mf6.ModflowGwfgwt(
            sim,
            exgtype="GWF6-GWT6",
            exgmnamea=gwfname,
            exgmnameb=gwtname,
            filename=f"{gwtname}.gwfgwt",
        )

    sim.write_simulation()
    # utils.prep_bins(sim_ws, src_path=src_path, get_only=['mf6', 'libmf6'], add_platform=False)
    
    return sim

def test01(request, prefix = 'test01'):

    '''Test 1: Simple 1D injection test with equilibrium phases'''	
    ### Model params and setup
    length_units = "meters"
    time_units = "days"

    nper = 1  # Number of periods
    nlay = 1  # Number of layers
    Lx = 0.5 #m
    ncol = 50 # Number of columns
    nrow = 1  # Number of rows
    delr = Lx/ncol #10.0  # Column width ($m$)
    delc = 1.0  # Row width ($m$)
    top = 0.  # Top of the model ($m$)
    botm = -1.0  # Layer bottom elevations ($m$)
    prsity = 0.32  # Porosity
    k11 = 1.0  # Horizontal hydraulic conductivity ($m/d$)
    k33 = k11  # Vertical hydraulic conductivity ($m/d$)

    tstep = 0.01  # Time step ($days$)
    perlen = 0.24  # Simulation time ($days$)
    nstp = perlen/tstep #100.0
    dt0 = perlen / nstp

    chdspd = [[(0, 0, ncol - 1), 1.]]  # Constant head boundary $m$
    strt = np.zeros((nlay, nrow, ncol), dtype=float)
    strt[0, 0, :] = 1  # Starting head ($m$)

    tdis_rc = []
    tdis_rc.append((perlen, nstp, 1.0))

    icelltype = 1  # Cell conversion type
    ibound = np.ones((nlay, nrow, ncol), dtype=int)
    ibound[0, 0, -1] = -1

    q=0.259 #m3/d

    wel_spd = [[(0,0,0), q]]

    #transport
    dispersivity = 0.0067 # Longitudinal dispersivity ($m$)

    # Set solver parameter values (and related)
    nouter, ninner = 100, 300
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    solutionsdf = pd.read_csv(os.path.join(dataws,f"{prefix}_solutions.csv"), comment = '#',  index_col = 0)
    solutions = utils.solution_df_to_dict(solutionsdf)
    #get postfix file
    equilibrium_phases = pd.read_csv(os.path.join(dataws,f"{prefix}_equilibrium_phases.csv"))
    equilibrium_phases = utils.parse_equilibriums_dataframe(equilibrium_phases)

    sol_ic = 1
    #add solutions to clss
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)
    #create equilibrium phases class
    equilibrium_phases = mup3d.EquilibriumPhases(equilibrium_phases)
    equilibrium_phases.set_ic(1)

    #create model class
    model = mup3d.Mup3d(prefix,solution, nlay, nrow, ncol)

    # set model workspace
    modelwd = os.path.join(cwd, f'{prefix}')
    model.set_wd(os.path.join(modelwd))
                 
    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')
    model.set_postfix(postfix)

    #set database
    database = os.path.join(databasews, f'pht3d_datab.dat')
    model.set_database(database)

    #include equilibrium phases in model class
    model.set_phases(equilibrium_phases)

    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    sol_spd = [2]
    wellchem.set_spd(sol_spd)
    model.set_chem_stress(wellchem)

    for i in range(len(wel_spd)):
        wel_spd[i].extend(model.wel.data[i])

    mf6sim = build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                    top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity, icelltype, hclose, 
                                    strt, rclose, relax, nouter, ninner)
    run_test(prefix, model, request=request, libname=lib_name, treshold = 0.1)

    return 

def test02(request, prefix = 'test02'):
    # General
    length_units = "meters"
    time_units = "days"

    # Model discretization
    nlay = 1  # Number of layers
    Lx = 0.4 #m
    ncol = 80 # Number of columns
    nrow = 1  # Number of rows
    delr = Lx/ncol #10.0  # Column width ($m$)
    delc = 1.0  # Row width ($m$)
    top = 1.  # Top of the model ($m$)
    # botm = 0.0  # Layer bottom elevations ($m$)
    zbotm = 0.
    botm = np.linspace(top, zbotm, nlay + 1)[1:]

    #tdis
    nper = 1  # Number of periods
    tstep = 1  # Time step ($days$)
    perlen = 24  # Simulation time ($days$)
    nstp = perlen/tstep #100.0
    dt0 = perlen / nstp
    tdis_rc = []
    tdis_rc.append((perlen, nstp, 1.0))

    #injection
    q = 0.007 #injection rate m3/d
    wel_spd = [[(0,0,0), q]]

    #hydraulic properties
    prsity = 0.35  # Porosity
    k11 = 1.0  # Horizontal hydraulic conductivity ($m/d$)
    k33 = k11  # Vertical hydraulic conductivity ($m/d$)
    strt = np.ones((nlay, nrow, ncol), dtype=float)*1

    # two chd one for tailings and conc and other one for hds 
    r_hd = 1
    strt = np.ones((nlay, nrow, ncol), dtype=float)

    chdspd = [[(i, 0, ncol-1), r_hd] for i in range(nlay)] # Constant head boundary $m$

    #transport
    dispersivity = 0.005 # Longitudinal dispersivity ($m$)
    disp_tr_vert = dispersivity*0.1 # Transverse vertical dispersivity ($m$)

    icelltype = 1  # Cell conversion type

    # Set solver parameter values (and related)
    nouter, ninner = 300, 600
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    solutionsdf = pd.read_csv(os.path.join(dataws,f"{prefix}_solutions.csv"), comment = '#',  index_col = 0)

    # solutions = utils.solution_csv_to_dict(os.path.join(dataws,f"{prefix}_solutions.csv"))
    solutions = utils.solution_df_to_dict(solutionsdf)

    # get equilibrium phases file
    equilibrium_phases = pd.read_csv(os.path.join(dataws,f"{prefix}_equilibrium_phases.csv"))
    equilibrium_phases["conc_mol_lb"] = [utils.concentration_volbulk_to_volwater(i, prsity)
                                         for i in equilibrium_phases["conc_mol_l"].values]
    equilibrium_phases = utils.parse_equilibriums_dataframe(equilibrium_phases)

    #assign solutions to grid
    sol_ic = np.ones((nlay, nrow, ncol), dtype=float)

    #add solutions to clss
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)

    #create equilibrium phases class
    equilibrium_phases = mup3d.EquilibriumPhases(equilibrium_phases)
    eqp_ic = 1
    # eqp_ic[3:,:,0]= -1 #boundary condation in layer 0 of no eq phases
    equilibrium_phases.set_ic(eqp_ic)

    #create model class
    model = mup3d.Mup3d(prefix,solution, nlay, nrow, ncol)

    # set model workspace
    modelwd = os.path.join(cwd, f'{prefix}')
    model.set_wd(os.path.join(modelwd))

    #set database
    database = os.path.join(databasews, f'pht3d_datab_walter1994.dat')
    model.set_database(database)

    #include equilibrium phases in model class
    model.set_phases(equilibrium_phases)

    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')
    model.set_postfix(postfix)
    model.set_config(
        reactive={
            "externalio": True
        }
    )
    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    sol_spd = [2]

    wellchem.set_spd(sol_spd)
    model.set_chem_stress(wellchem)


    for i in range(len(wel_spd)):
        wel_spd[i].extend(model.wel.data[i])

    mf6sim = build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                    top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity, icelltype, hclose, 
                                    strt, rclose, relax, nouter, ninner)
    run_test(prefix, model, request=request, libname=lib_name, treshold = 0.1)

def test03(request, prefix = 'test03'):
    length_units = "meters"
    time_units = "days"

    # Model discretization
    nlay = 10  # Number of layers
    Lx = 100 #m
    ncol = 25 # Number of columns
    nrow = 1  # Number of rows
    delr = Lx/ncol #10.0  # Column width ($m$)
    delc = 1.0  # Row width ($m$)
    top = 10.  # Top of the model ($m$)
    # botm = 0.0  # Layer bottom elevations ($m$)
    zbotm = 0.
    botm = np.linspace(top, zbotm, nlay + 1)[1:]

    #tdis
    nper = 1  # Number of periods
    tstep = 20  # Time step ($days$)
    perlen = 2000  # Simulation time ($days$)
    nstp = perlen/tstep #100.0
    dt0 = perlen / nstp
    tdis_rc = []
    tdis_rc.append((perlen, nstp, 1.0))

    #hydraulic properties
    prsity = 0.35  # Porosity
    k11 = 1.0  # Horizontal hydraulic conductivity ($m/d$)
    k33 = k11  # Vertical hydraulic conductivity ($m/d$)
    strt = np.ones((nlay, nrow, ncol), dtype=float)*10
    # two chd one for tailings and conc and other one for hds 

    l_hd = 12
    r_hd = 10
    strt = np.ones((nlay, nrow, ncol), dtype=float)*10
    strt[:, 0, 0] = l_hd  # Starting head ($m$)

    chdspd = [[(i, 0, 0), l_hd] for i in range(nlay)] # Constant head boundary $m$
    chdspd.extend([(i, 0, ncol - 1), r_hd] for i in range(nlay))


    #transport
    dispersivity = 2.5 # Longitudinal dispersivity ($m$)
    disp_tr_vert = 0.025 # Transverse vertical dispersivity ($m$)

    icelltype = 0  # Cell conversion type

    # Set solver parameter values (and related)
    nouter, ninner = 300, 600
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    solutionsdf = pd.read_csv(os.path.join(dataws,f"{prefix}_solutions.csv"), comment = '#',  index_col = 0)

    # solutions = utils.solution_csv_to_dict(os.path.join(dataws,f"{prefix}_solutions.csv"))
    solutions = utils.solution_df_to_dict(solutionsdf)
    # get equilibrium phases file
    equilibrium_phases = pd.read_csv(os.path.join(dataws,f"{prefix}_equilibrium_phases.csv"))
    equilibrium_phases["conc_mol_lb"] = [utils.concentration_volbulk_to_volwater(i, prsity)
                                         for i in equilibrium_phases["conc_mol_l"].values]
    equilibrium_phases = utils.parse_equilibriums_dataframe(equilibrium_phases)

    #assign solutions to grid
    sol_ic = np.ones((nlay, nrow, ncol), dtype=int)

    #add solutions to clss
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)

    #create equilibrium phases class
    equilibrium_phases = mup3d.EquilibriumPhases(equilibrium_phases)
    eqp_ic = np.ones((nlay, nrow, ncol), dtype=int)*1
    eqp_ic[3:,:,0]= -1 #boundary condation in layer 0 of no eq phases
    equilibrium_phases.set_ic(eqp_ic)

    #create model class
    model = mup3d.Mup3d(prefix,solution, nlay, nrow, ncol)

    # set model workspace
    modelwd = os.path.join(cwd, f'{prefix}')
    model.set_wd(os.path.join(modelwd))

    #set database
    database = os.path.join(databasews, f'pht3d_datab_walter1994.dat')
    model.set_database(database)

    #include equilibrium phases in model class
    model.set_equilibrium_phases(equilibrium_phases)

    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')
    model.set_postfix(postfix)
    model.initialize()

    wellchem = mup3d.ChemStress('chdtail')
    sol_spd = [2]
    wellchem.set_spd(sol_spd)
    model.set_chem_stress(wellchem)

    for i in range(len(chdspd)):
        if i<3:
            chdspd[i].extend(model.chdtail.data[0])
        else:
            chdspd[i].extend(np.zeros_like(model.chdtail.data[0]))

    mf6sim = build_mf6_2d_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                 top, botm, chdspd, prsity, k11, k33, dispersivity, disp_tr_vert,icelltype, hclose,
                                 strt, rclose, relax, nouter, ninner)
    
    run_test(prefix, model, request=request, libname=lib_name, treshold = 0.1)


def test04(request, prefix = 'test04'):
    '''Test 4: Test 1: Simple 1D injection test with cation exchange from phreeqc'''
    # General
    length_units = "meters"
    time_units = "days"

    # Model discretization
    nlay = 1  # Number of layers
    Lx = 0.08 #m
    ncol = 40 # Number of columns
    nrow = 1  # Number of rows
    delr = Lx/ncol #10.0  # Column width ($m$)
    delc = 1.0  # Row width ($m$)
    top = 1.  # Top of the model ($m$)
    # botm = 0.0  # Layer bottom elevations ($m$)
    zbotm = 0.
    botm = np.linspace(top, zbotm, nlay + 1)[1:]

    #tdis
    nper = 1  # Number of periods
    tstep = 0.002  # Time step ($days$)
    perlen = 0.24  # Simulation time ($days$)
    nstp = perlen/tstep #100.0
    dt0 = perlen / nstp
    tdis_rc = []
    tdis_rc.append((perlen, nstp, 1.0))

    #injection
    q = 1 #injection rate m3/d
    wel_spd = [[(0,0,0), q]]

    #hydraulic properties
    prsity = 1 # Porosity
    k11 = 1.0  # Horizontal hydraulic conductivity ($m/d$)
    k33 = k11  # Vertical hydraulic conductivity ($m/d$)
    strt = np.ones((nlay, nrow, ncol), dtype=float)*1

    # two chd one for tailings and conc and other one for hds 
    r_hd = 1
    strt = np.ones((nlay, nrow, ncol), dtype=float)
    chdspd = [[(i, 0, ncol-1), r_hd] for i in range(nlay)] # Constant head boundary $m$
    #transport
    dispersivity = 0.002 # Longitudinal dispersivity ($m$)
    disp_tr_vert = dispersivity*0.1 # Transverse vertical dispersivity ($m$)
    icelltype = 1  # Cell conversion type

    # Set solver parameter values (and related)
    nouter, ninner = 300, 600
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    solutionsdf = pd.read_csv(os.path.join(dataws,f"{prefix}_solutions.csv"), comment = '#',  index_col = 0)
    # solutions = utils.solution_csv_to_dict(os.path.join(dataws,f"{prefix}_solutions.csv"))
    solutions = utils.solution_df_to_dict(solutionsdf)
    #get postfix file
    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')

    #assign solutions to grid
    sol_ic = np.ones((nlay, nrow, ncol), dtype=float)
    #add solutions to clss
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)

    excdf = pd.read_csv(os.path.join(dataws,f"{prefix}_exchange.csv"), comment = '#',  index_col = 0)
    exchange_dict = {0:excdf.T.to_dict(index='comp')}
    exchanger = mup3d.ExchangePhases(exchange_dict)
    exchanger.set_equilibrate_solutions([1])
    exchanger.set_ic(np.ones((nlay, nrow, ncol), dtype=float))

    #create model class
    model = mup3d.Mup3d(prefix,solution, nlay, nrow, ncol)

    # set model workspace
    modelwd = os.path.join(cwd, f'{prefix}')
    model.set_wd(os.path.join(modelwd))

    #set database
    database = os.path.join(databasews, f'pht3d_datab.dat')
    model.set_database(database)
    model.set_exchange_phases(exchanger)

    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')
    model.set_postfix(postfix)

    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    sol_spd = [2]
    wellchem.set_spd(sol_spd)
    model.set_chem_stress(wellchem)

    for i in range(len(wel_spd)):
        wel_spd[i].extend(model.wel.data[i])

    mf6sim = build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                    top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity, icelltype, hclose, 
                                    strt, rclose, relax, nouter, ninner)
    
    run_test(prefix, model, request=request, libname=lib_name, treshold = 0.02)



def test05(request, prefix = 'test05'):
    '''Test 5: oxidation with pyrite 1D test
    This tests equilibrum phases, scm, kinetics and exchange    
    '''
    # General
    length_units = "meters"
    time_units = "days"

    # Model discretization
    nlay = 1  # Number of layers
    Lx = 0.053 #m
    ncol = 16 # Number of columns
    nrow = 1  # Number of rows
    delr = Lx/ncol #10.0  # Column width ($m$)
    delc = 1 # Row width ($m$)
    top = 2.87433E-03  # Top of the model ($m$)
    # botm = 0.0  # Layer bottom elevations ($m$)
    zbotm = 0.
    botm = np.linspace(top, zbotm, nlay + 1)[1:]

    #tdis
    nper = 2  # Number of periods
    nstp = [64, 100]  # Number of time steps
    # nstp = [i*10 for i in nstp]
    perlen = [ 0.9333, 1.45833]  # Simulation time ($days$)#100.0
    # dt0 = perlen / nstp
    tsmult = [1.0, 1.0]  # Time step multiplier
    tdis_rc = [(kper, kstep, ts) for kper, kstep, ts in zip(perlen, nstp, tsmult)]

    #injection
    q = 2.4e-4 #injection rate m3/d
    wel_spd = {i: [[(0,0,0), q]] for i in range(0, len(perlen))}


    #hydraulic properties
    prsity = 0.376 # Porosity
    k11 = 1.0  # Horizontal hydraulic conductivity ($m/d$)
    k33 = k11  # Vertical hydraulic conductivity ($m/d$)
    strt = np.ones((nlay, nrow, ncol), dtype=float)*1
    # two chd one for tailings and conc and other one for hds 

    # two chd one for tailings and conc and other one for hds 
    r_hd = 1
    strt = np.ones((nlay, nrow, ncol), dtype=float)

    chdspd = [[(i, 0, ncol-1), r_hd] for i in range(nlay)] # Constant head boundary $m$


    #transport
    dispersivity = 0.00537 #7.5e-5 Longitudinal dispersivity ($m$)

    icelltype = 1  # Cell conversion type

    # Set solver parameter values (and related)
    nouter, ninner = 300, 600
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    solutionsdf = pd.read_csv(os.path.join(dataws,f"{prefix}_solutions.csv"), comment = '#',  index_col = 0)

    solutions = utils.solution_df_to_dict(solutionsdf)
    solutions
    # #assign solutions to grid
    sol_ic = np.ones((nlay, nrow, ncol), dtype=float)
    # sol_ic = 1
    #add solutions to clss
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)

    #exchange
    excdf = pd.read_csv(os.path.join(dataws,f"{prefix}_exchange.csv"), comment = '#',  index_col = 0)
    excdf = pd.read_csv(os.path.join(dataws,f"{prefix}_exchange.csv"), comment = '#',  index_col = 0)
    # exchangerdic = utils.solution_df_to_dict(excdf)
    excdf.columns=[0,1,2,3]
    exchanger_dict = excdf.to_dict()
    for k, subdict in exchanger_dict.items():
        for key in subdict:
            subdict[key] = {'m0': subdict[key]}

    exchanger = mup3d.ExchangePhases(exchanger_dict)
    exchanger_ic = np.ones((nlay, nrow, ncol), dtype=float)
    exchanger_ic[0,0,:4] = 1
    exchanger_ic[0,0,4:8] = 2
    exchanger_ic[0,0,8:12] = 3
    exchanger_ic[0,0,12:] = 4


    exchanger.set_ic(exchanger_ic)
    eq_solutions = [1,1,1,1]
    exchanger.set_equilibrate_solutions(eq_solutions)

    #kinetics
    df = pd.read_csv(os.path.join(dataws,f"{prefix}_kinetic_phases.csv"))
    kin_phases=utils.parse_kinetics_dataframe(df)
    orgsed_form = 'Orgc_sed -1.0 C 1.0' 
    kin_phases[1]['Orgc_sed']['formula'] = orgsed_form
    kinetics = mup3d.KineticPhases(kin_phases)
    kinetics.set_ic(1)

    #equilibrium phases
    df = pd.read_csv(os.path.join(dataws,f"{prefix}_equilibrium_phases.csv"))
    equ_phases = utils.parse_equilibriums_dataframe(df)

    equilibriums = mup3d.EquilibriumPhases(equ_phases)
    equilibriums.set_ic(1)

    #surfaces
    surfdic = utils.surfaces_csv_to_dict(os.path.join(dataws,f"{prefix}_surfaces.csv"))
    surfaces = mup3d.SurfacePhases(surfdic)
    surfaces.set_ic(1)
    # surfaces.set_options(['no_edl'])

    #create model class
    model = mup3d.Mup3d(prefix,solution, nlay, nrow, ncol)

    #set model workspace
    modelwd = os.path.join(cwd, f'{prefix}')
    model.set_wd(modelwd)

    # #set database
    database = os.path.join(databasews, f'ex5.dat')
    model.set_database(database)


    model.set_initial_temp([7., 7., 7.])
    # #get postfix file
    postfix = os.path.join(dataws, f'{prefix}_postfix.phqr')
    model.set_postfix(postfix)

    model.set_exchange_phases(exchanger)
    model.set_phases(kinetics)
    model.set_phases(equilibriums)
    model.set_phases(surfaces)

    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    sol_spd = [2,3]
    sol_spd
    wellchem.set_spd(sol_spd)
    model.set_chem_stress(wellchem)


    for key in wel_spd.keys():
        for i in range(len(wel_spd[key])):
            wel_spd[key][i].extend(model.wel.data[key])

    mf6sim = build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                        top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity, icelltype, hclose, 
                                        strt, rclose, relax, nouter, ninner)
    
    run_test(prefix, model, request=request, test_cli=True, libname=lib_name, treshold = 0.02)

def test05_from_mf6(request, prefix = 'test05'):
    '''Test 5 via the transport-first from_mf6 workflow.

    Same pyrite 1D oxidation column as test05 (equilibrium phases, SCM, kinetics,
    exchange), but built by wrapping an existing flopy sim (GWF + one conservative
    tracer GWT) with Mup3d.from_mf6 and switching the injected solution per stress
    period through ChemStress('wel', type='aux').set_spd({0:[2], 1:[3]}). The output
    must match the same benchmark as test05 (benchmark/test05_benchmark.csv).
    '''
    # General
    length_units = "meters"
    time_units = "days"

    # Model discretization (identical to test05)
    nlay = 1
    Lx = 0.053
    ncol = 16
    nrow = 1
    delr = Lx/ncol
    delc = 1
    top = 2.87433E-03
    zbotm = 0.
    botm = np.linspace(top, zbotm, nlay + 1)[1:]

    # tdis
    nper = 2
    nstp = [64, 100]
    perlen = [0.9333, 1.45833]
    tsmult = [1.0, 1.0]
    tdis_rc = [(kper, kstep, ts) for kper, kstep, ts in zip(perlen, nstp, tsmult)]

    # injection — WEL carries one 'tracer' aux (placeholder value); from_mf6
    # replaces it with one aux column per component using the ChemStress mapping.
    q = 2.4e-4
    wel_spd = {i: [[(0, 0, 0), q, 1.0]] for i in range(0, len(perlen))}

    # hydraulic properties
    prsity = 0.376
    k11 = 1.0
    k33 = k11
    r_hd = 1
    strt = np.ones((nlay, nrow, ncol), dtype=float)
    chdspd = [[(i, 0, ncol-1), r_hd] for i in range(nlay)]

    # transport
    dispersivity = 0.00537
    icelltype = 1
    nouter, ninner = 300, 600
    hclose, rclose, relax = 1e-6, 1e-6, 1.0

    # chemistry (identical to test05)
    solutionsdf = pd.read_csv(os.path.join(dataws, f"{prefix}_solutions.csv"), comment='#', index_col=0)
    solutions = utils.solution_df_to_dict(solutionsdf)
    sol_ic = np.ones((nlay, nrow, ncol), dtype=float)
    solution = mup3d.Solutions(solutions)
    solution.set_ic(sol_ic)

    excdf = pd.read_csv(os.path.join(dataws, f"{prefix}_exchange.csv"), comment='#', index_col=0)
    excdf.columns = [0, 1, 2, 3]
    exchanger_dict = excdf.to_dict()
    for k, subdict in exchanger_dict.items():
        for key in subdict:
            subdict[key] = {'m0': subdict[key]}
    exchanger = mup3d.ExchangePhases(exchanger_dict)
    exchanger_ic = np.ones((nlay, nrow, ncol), dtype=float)
    exchanger_ic[0, 0, :4] = 1
    exchanger_ic[0, 0, 4:8] = 2
    exchanger_ic[0, 0, 8:12] = 3
    exchanger_ic[0, 0, 12:] = 4
    exchanger.set_ic(exchanger_ic)
    exchanger.set_equilibrate_solutions([1, 1, 1, 1])

    df = pd.read_csv(os.path.join(dataws, f"{prefix}_kinetic_phases.csv"))
    kin_phases = utils.parse_kinetics_dataframe(df)
    kin_phases[1]['Orgc_sed']['formula'] = 'Orgc_sed -1.0 C 1.0'
    kinetics = mup3d.KineticPhases(kin_phases)
    kinetics.set_ic(1)

    df = pd.read_csv(os.path.join(dataws, f"{prefix}_equilibrium_phases.csv"))
    equ_phases = utils.parse_equilibriums_dataframe(df)
    equilibriums = mup3d.EquilibriumPhases(equ_phases)
    equilibriums.set_ic(1)

    surfdic = utils.surfaces_csv_to_dict(os.path.join(dataws, f"{prefix}_surfaces.csv"))
    surfaces = mup3d.SurfacePhases(surfdic)
    surfaces.set_ic(1)

    # transport-first flopy sim: GWF + single conservative tracer GWT
    src_ws = os.path.join(cwd, f'{prefix}_from_mf6_src')
    sim = build_mf6_1d_transport_first_model(
        src_ws, prefix, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol,
        delr, delc, top, botm, wel_spd, chdspd, prsity, k11, k33, dispersivity,
        icelltype, strt, hclose, rclose, relax, nouter, ninner,
    )

    # build the reactive model by cloning the tracer GWT per component
    model = mup3d.Mup3d.from_mf6(sim, solution, name=prefix, gwt_name='tracer')
    model.set_wd(os.path.join(cwd, f'{prefix}_from_mf6'))
    model.set_database(os.path.join(databasews, 'ex5.dat'))
    model.set_initial_temp([7., 7., 7.])
    model.set_postfix(os.path.join(dataws, f'{prefix}_postfix.phqr'))
    model.set_exchange_phases(exchanger)
    model.set_phases(kinetics)
    model.set_phases(equilibriums)
    model.set_phases(surfaces)
    model.initialize()

    wellchem = mup3d.ChemStress('wel', type='aux')
    wellchem.set_spd({0: [2], 1: [3]})  # period 0 -> solution 2, period 1 -> solution 3
    model.set_chem_stress(wellchem)

    model.write_simulation()

    # compare against the SAME benchmark as test05
    run_test(prefix, model, request=request, test_cli=True, libname=lib_name, treshold=0.02)


def decay_analytical(x, t, v, D, k, C0, Ci):
    '''van Genuchten & Alves (1982): semi-infinite column, flux inlet at C0, initial Ci,
    first-order decay k.'''
    from scipy.special import erfc, erfcx

    def e_erfc(a, z):  # exp(a) * erfc(z) without overflow
        z = np.asarray(z, float)
        return np.where(z > 0, np.exp(a - z**2) * erfcx(np.abs(z)), np.exp(a) * erfc(z))

    s = 2 * np.sqrt(D * t)
    u = v * np.sqrt(1 + 4 * k * D / v**2)
    A = (v / (v + u) * e_erfc((v - u) * x / (2 * D), (x - u * t) / s)
         + v / (v - u) * e_erfc((v + u) * x / (2 * D), (x + u * t) / s)
         + v**2 / (2 * k * D) * e_erfc(v * x / D - k * t, (x + v * t) / s))
    B = (1 - 0.5 * erfc((x - v * t) / s)
         - np.sqrt(v**2 * t / (np.pi * D)) * np.exp(-(x - v * t)**2 / (4 * D * t))
         + 0.5 * (1 + v * x / D + v**2 * t / D) * e_erfc(v * x / D, (x + v * t) / s))
    return C0 * A + Ci * np.exp(-k * t) * B


@pytest.mark.parametrize("nstp, tsmult, react_every", [(60, 1.0, 1), (20, 1.1, 1), (60, 1.0, 5)],
                         ids=["const_dt", "tsmult", "user_timing"])
def test06_decay(nstp, tsmult, react_every, prefix='test06'):
    '''Test 6: 1D transport with first-order KINETICS decay vs. analytical solution.

    Checks the reaction time step handed to PhreeqcRM: ahead of the front the column stays
    uniform, transport does nothing, and the exact answer is Ci*exp(-k*t). This catches a
    lagged dt (previous step's dt) and skipping of kinetic cells by the reaction mask.
    With react_every > 1 reactions run only every Nth step (timing='user'), which catches
    kinetics integrating one step instead of the time since the last reaction.
    Same setup as benchmark/decay1d.
    '''
    length_units, time_units = "meters", "days"
    nper, nlay, nrow, ncol = 1, 1, 1, 100
    delr, delc, top, botm = 0.1, 1.0, 1.0, 0.0
    prsity = 0.3
    v = 0.1                          # pore velocity (m/d)
    dispersivity = 0.05              # m
    k = 0.03                         # first-order decay (1/d)
    C0, Ci = 1e-3, 5e-4              # inflow / initial Tr (mol/kgw)
    T = 60.0                         # d
    tdis_rc = [(T, nstp, tsmult)]

    solution = mup3d.Solutions({'pH': [7.0, 7.0], 'Na': [1e-3, 1e-3], 'Cl': [1e-3, 1e-3], 'Tr': [Ci, C0]})
    solution.set_ic(1)
    kinetics = mup3d.KineticPhases({1: {'Decay': {'m0': 1.0, 'parms': [k / 86400], 'formula': 'Tr 1'}}})
    kinetics.set_ic(1)

    model = mup3d.Mup3d(prefix, solution, nlay, nrow, ncol)
    model.set_wd(os.path.join(cwd, f'{prefix}_{"const" if tsmult == 1.0 else "tsmult"}'
                                   f'{"" if react_every == 1 else "_user"}'))
    model.set_postfix(os.path.join(dataws, f'{prefix}_postfix.phqr'))
    model.set_database(os.path.join(databasews, 'decay1d_datab.dat'))
    model.set_phases(kinetics)
    if react_every > 1:
        model.set_config(reactive={"timing": "user",
                                   "tsteps": [[1, kstp] for kstp in range(react_every, nstp + 1, react_every)]})
    # config always adds step (1, 1) to the user list
    react_steps = [kstp for kstp in range(1, nstp + 1) if kstp == 1 or kstp % react_every == 0]
    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    wel_spd = [[(0, 0, 0), v * prsity] + list(model.wel.data[0])]
    chdspd = [[(0, 0, ncol - 1), 1.0]]
    strt = np.ones((nlay, nrow, ncol))

    build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                 top, botm, wel_spd, chdspd, prsity, 1.0, 1.0, dispersivity, 0, 1e-10,
                                 strt, 1e-10, 1.0, 100, 300)
    assert model.run(libname=lib_name)

    out = pd.read_csv(os.path.join(model.wd, 'sout.csv'))
    dts = np.full(nstp, T / nstp) if tsmult == 1.0 else T * (tsmult - 1) / (tsmult**nstp - 1) * tsmult**np.arange(nstp)
    out['t'] = np.repeat(np.cumsum(dts), ncol)       # end of each MF6 step
    # sout holds stale values between reactions, so check reaction steps only
    out = out[np.repeat(np.isin(np.arange(1, nstp + 1), react_steps), ncol)]
    x = (out.cell.values[:ncol] - 0.5) * delr

    # uniform zone (x = 9.05 m, front still >= 5 m away for t <= 40 d): exact Ci*exp(-k*t)
    s = out[(out.cell == 91) & (out.t <= 40.0)]
    err = np.abs(s.Tr / (Ci * np.exp(-k * s.t)) - 1)
    assert err.max() < 1e-3, f"uniform-zone decay off by {err.max():.2%}"

    # behind the front at T: operator-splitting error ~ k*dt/2 (PHREEQC TRANSPORT: 1.5 %)
    if tsmult == 1.0:
        end = out[np.isclose(out.t, T)].sort_values('cell')
        behind = x < 4.0
        exact = decay_analytical(x[behind], T, v, dispersivity * v, k, C0, Ci)
        err = np.abs(end.Tr.values[behind] / exact - 1)
        tol = 0.05 if react_every == 1 else 0.15  # splitting error grows with the reaction interval (3.9 % -> 12.3 %)
        assert err.max() < tol, f"profile behind front off by {err.max():.2%}"

@pytest.mark.parametrize("react_every", [1, 5], ids=["all", "user_timing"])
def test06_total_time(react_every, prefix='test06'):
    '''Test 6b: a rate that depends on TOTAL_TIME, dC/dt = -a*t*C.

    Ahead of the inflow front transport does nothing, so the exact answer is Ci*exp(-a*t**2/2).
    This checks that PhreeqcRM's clock follows MF6 time, also when reactions skip steps.
    '''
    nper, nlay, nrow, ncol = 1, 1, 1, 100
    prsity, v = 0.3, 0.1
    a = 1e-3                         # 1/d2
    Ci = 5e-4
    T, nstp = 60.0, 60

    solution = mup3d.Solutions({'pH': [7.0, 7.0], 'Na': [1e-3, 1e-3], 'Cl': [1e-3, 1e-3], 'Tr': [Ci, Ci]})
    solution.set_ic(1)
    kinetics = mup3d.KineticPhases({1: {'TimeDecay': {'m0': 1.0, 'parms': [a / 86400**2], 'formula': 'Tr 1'}}})
    kinetics.set_ic(1)

    model = mup3d.Mup3d(prefix, solution, nlay, nrow, ncol)
    model.set_wd(os.path.join(cwd, f'{prefix}_total_time{"" if react_every == 1 else "_user"}'))
    model.set_postfix(os.path.join(dataws, f'{prefix}_postfix.phqr'))
    model.set_database(os.path.join(databasews, 'decay1d_datab.dat'))
    model.set_phases(kinetics)
    if react_every > 1:
        model.set_config(reactive={"timing": "user",
                                   "tsteps": [[1, kstp] for kstp in range(react_every, nstp + 1, react_every)]})
    model.initialize()

    wellchem = mup3d.ChemStress('wel')
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    wel_spd = [[(0, 0, 0), v * prsity] + list(model.wel.data[0])]
    chdspd = [[(0, 0, ncol - 1), 1.0]]
    strt = np.ones((nlay, nrow, ncol))

    build_mf6_1d_injection_model(model, nper, [(T, nstp, 1.0)], "meters", "days", nlay, nrow, ncol, 0.1, 1.0,
                                 1.0, 0.0, wel_spd, chdspd, prsity, 1.0, 1.0, 0.05, 0, 1e-10,
                                 strt, 1e-10, 1.0, 100, 300)
    assert model.run(libname=lib_name)

    out = pd.read_csv(os.path.join(model.wd, 'sout.csv'))
    out['t'] = np.repeat(np.arange(1, nstp + 1) * T / nstp, ncol)
    react_steps = [kstp for kstp in range(1, nstp + 1) if kstp == 1 or kstp % react_every == 0]
    out = out[np.repeat(np.isin(np.arange(1, nstp + 1), react_steps), ncol)]
    s = out[out.cell == 91]  # x = 9.05 m, inflow front (undecayed water) is still >= 3 m away at T
    err = np.abs(s.Tr / (Ci * np.exp(-a * s.t**2 / 2)) - 1)
    assert err.max() < 1e-3, f"TOTAL_TIME decay off by {err.max():.2%}"

def test07_no_react_cells(prefix='test07'):
    '''Test 7: cells listed in no_react_cells are excluded from reactions but still transported.

    A simple 1D simulation of a NaCl front in a column, performed in two runs: one with reactions 
    enabled in all cells and one with the second half of the column cells set as no_react_cells. 
    Since no reactions occur, the Cl- concentration profiles produced by MODFLOW should 
    be identical in both runs. The results are read from Cl.ucn rather than sout.csv, 
    because PhreeqcRM returns no selected-output value (1e30) for excluded cells.
    '''
    length_units, time_units = "meters", "days"
    nper, nlay, nrow, ncol = 1, 1, 1, 20
    delr, delc, top, botm = 1.0, 1.0, 1.0, 0.0
    porosity = 0.25
    q = 0.5                          # inflow (m3/d): pore velocity 2 m/d, front at 20 m after 10 d
    dispersivity = 0.1               # m
    tdis_rc = [(10.0, 20, 1.0)]

    cl = {}
    for label, no_react in [('all', None), ('half', list(range(ncol // 2, ncol)))]:
        solution = mup3d.Solutions({'pH': [7.0, 7.0], 'Na': [1e-6, 1e-3], 'Cl': [1e-6, 1e-3]})
        solution.set_ic(1)

        model = mup3d.Mup3d(prefix, solution, nlay, nrow, ncol)
        model.set_wd(os.path.join(cwd, f'{prefix}_{label}'))
        model.set_database(os.path.join(databasews, 'phreeqc.dat'))
        if no_react is not None:
            model.config.solver['no_react_cells'] = no_react
        model.initialize()

        wellchem = mup3d.ChemStress('wel')
        wellchem.set_spd([2])
        model.set_chem_stress(wellchem)
        wel_spd = [[(0, 0, 0), q] + list(model.wel.data[0])]
        chdspd = [[(0, 0, ncol - 1), 1.0]]
        strt = np.ones((nlay, nrow, ncol))

        build_mf6_1d_injection_model(model, nper, tdis_rc, length_units, time_units, nlay, nrow, ncol, delr, delc,
                                     top, botm, wel_spd, chdspd, porosity, 10.0, 10.0, dispersivity, 0, 1e-10,
                                     strt, 1e-10, 1.0, 100, 300)
        assert model.run(libname=lib_name)
        ucn = flopy.utils.HeadFile(os.path.join(model.wd, 'Cl.ucn'), text='concentration')
        cl[label] = ucn.get_data()[0, 0]

    # Checks that the front has reached the no_react cells
    assert cl['all'][ncol // 2] > 0.5 * cl['all'][0], "front did not reach the no_react cells"
    np.testing.assert_allclose(cl['half'], cl['all'], rtol=1e-6)

def test_mf6_bin():
    '''Test that mf6 binary is available'''
    import subprocess as sp
    try:
        result = sp.run(['mf6', '--version'], capture_output=True, text=True, check=True)
        print("MODFLOW 6 binary is available.")
        print("Version info:", result.stdout)
    except FileNotFoundError:
        pytest.skip("MODFLOW 6 binary 'mf6' not found. Skipping test.")
    except sp.CalledProcessError as e:
        pytest.fail(f"Error occurred while checking MODFLOW 6 binary: {e}")

def get_test_dirs():
    '''Get test directories'''
    testdirs = [f for f in os.listdir(cwd) if os.path.isdir(os.path.join(cwd, f)) and f.startswith('test') and not f.endswith('yaml')]
    # assert len(testdirs) > 0
    # assert testdirs[0] == 'test01'
    return testdirs

@pytest.mark.parametrize(
    'prefix',
    get_test_dirs()
)
@pytest.mark.skip
def test_yaml(prefix):
    '''tests running form yaml files
    '''	
    wd = os.path.join(cwd, f'{prefix}_yaml')
    #copy files to prefix_yaml with shutil
    if not os.path.exists(wd):
        os.makedirs(wd)
    for file in os.listdir(os.path.join(cwd, prefix)):
        shutil.copy(os.path.join(cwd, prefix, file), wd)
    run_yaml(wd)
    benchmarkdf = get_benchmark_results(prefix)
    testdf = pd.read_csv(os.path.join(cwd, wd,f"sout.csv"), index_col = 0)
    compare_results(benchmarkdf, testdf)

@pytest.mark.skip
def test01_yaml(prefix = 'test01'):

    '''Test 1: Simple 1D injection test with equilibrium phases
        Running from files insted of python memory
    '''	
    wd = os.path.join(cwd, f'{prefix}_yaml')
    #copy files to prefix_yaml with shutil
    if not os.path.exists(wd):
        os.makedirs(wd)
    for file in os.listdir(os.path.join(cwd, prefix)):
        shutil.copy(os.path.join(cwd, prefix, file), wd)
    run_yaml(wd)
    benchmarkdf = get_benchmark_results(prefix)
    testdf = pd.read_csv(os.path.join(cwd, wd,f"sout.csv"), index_col = 0)
    compare_results(benchmarkdf, testdf)


def get_benchmark_results(prefix):
    '''Get benchmark results'''
    benchwd = os.path.join(cwd, "benchmark")
    benchmarkdf = pd.read_csv(os.path.join(benchwd,f"{prefix}_benchmark.csv"), index_col = 0)
    return benchmarkdf

def get_benchmark_path(prefix):
    return Path(cwd) / "benchmark" / f"{prefix}_benchmark.csv"

def get_test_results(model):
    '''Get test results'''
    testdf = pd.read_csv(os.path.join(model.wd,f"sout.csv"), index_col = 0)
    return testdf

def compare_results(benchmarkdf, testdf, treshold = 0.01, atol=None):
    '''Compare benchmark and test results'''

    # Align testdf to benchmark columns — testdf may have extra spatial columns
    # added by the SelectedOutput improvements (#26)
    shared_cols = [c for c in benchmarkdf.columns if c in testdf.columns]
    testdf = testdf[shared_cols]
    benchmarkdf = benchmarkdf[shared_cols]

    # assert both dataframes have the same shape
    assert benchmarkdf.shape == testdf.shape
    # assert both dataframes have the same columns
    assert benchmarkdf.columns.tolist() == testdf.columns.tolist()
    # assert both dataframes have the same indices (allow float64 platform differences)
    assert np.allclose(benchmarkdf.index.tolist(), testdf.index.tolist(), rtol=1e-10, atol=0)
    # iterate each column and each index and assert an absolute difference less than 0.01
    # skip spatial metadata columns
    spatial_cols = {"cell", "layer", "row", "col", "cell2d"}
    for col in [c for c in benchmarkdf.columns if c not in spatial_cols]:
        col_atol = (atol or {}).get(col, 0)
        checkerarr = np.isclose(testdf.loc[:, col].values, benchmarkdf.loc[:, col].values, rtol=treshold, atol=col_atol)
        lenarr = len(checkerarr)
        #get percentage of True
        perc = sum(checkerarr)/lenarr
        assert perc >= 0.99
        # assert all(i < treshold for i in np.abs(benchmarkdf.loc[:, col].values - testdf.loc[:, col].values))

def run_yaml(prefix):
    '''Run model from yaml file'''
    wd = os.path.join(prefix)
    #run the model
    mup3d.solve(wd)
    return

def run_test(prefix, model, request=None, test_cli = False, libname = None, *args, **kwargs):
    # for nthread in [1]:
        #try to run the model if success print test passed
    nthread = 1
    if test_cli:
        #run from cli
        bwd = os.getcwd()
        os.chdir(model.wd)
        #copy from env
        shutil.copy2(lib_name, f"./libmf6{lib_ext}")
        import subprocess as sp
        sp.run(['mf6rtm'])
        os.chdir(bwd)
    else:
        model.run(reactive=False, libname=libname)
        success = model.run(reactive=True, nthread=nthread, libname=libname)
        assert success

    testdf = get_test_results(model)

    if request is not None and request.config.getoption("--update-benchmarks"):
        testdf.to_csv(get_benchmark_path(prefix))
        return

    benchmarkdf = get_benchmark_results(prefix)
    compare_results(benchmarkdf, testdf, *args, **kwargs)

    return

# @pytest.fixture
# def cleanup():
#     '''Cleanup test files'''
#     #get all folders that start with 'test_'
#     testdirs = [f for f in os.listdir(cwd) if os.path.isdir(os.path.join(cwd, f)) and f.startswith('test')]
#     # delete all test folders
#     for folder in testdirs:
#         shutil.rmtree(os.path.join(cwd, folder))


    # if os.path.exists(prefix):
    #     pass
    #     # shutil.rmtree(prefix, onerror=make_dir_writable)
    # return



# ---------------------------------------------------------------- dual-domain (IST) with immobile chemistry
# 1D column, test01 chemistry. MF6 IST holds the mobile-immobile exchange; mf6rtm reacts the immobile water
# with a second PhreeqcRM. Reference: the same MF6 model with first-order decay built into IST (and MST).
DDMT_NCOL, DDMT_LX, DDMT_Q, DDMT_DISP = 40, 0.4, 0.2, 0.004   # m, m, m3/d (1 m2 cross-section), m
DDMT_PERLEN, DDMT_NSTP = 1.6, 160
DDMT_TM, DDMT_TI, DDMT_ZETA = 0.32, 0.08, 2.0                 # mobile/immobile water content, exchange (1/d)
DDMT_K_IM, DDMT_K_M = 3.0, 1.0                                # first-order Cl decay (1/d), immobile and mobile


def _ddmt_postfix(ws, rate):
    """test01 postfix plus first-order Cl removal as MgCl2 (charge neutral); rate in 1/d"""
    post = Path(ws) / "decay_postfix.phqr"
    post.write_text(f"""RATES
Cl
-start
10 k = {rate} / 86400
20 moles = -k * TOT("Cl") / 2 * TIME
30 SAVE moles
-end
""" + Path(dataws, "test01_postfix.phqr").read_text())
    return post


def _ddmt_model(ws, rate=None, ic=1):
    """Mup3d 1D column (test01 solutions, initial solution ic); with rate, first-order Cl decay as KINETICS"""
    sol = utils.solution_df_to_dict(pd.read_csv(os.path.join(dataws, "test01_solutions.csv"), comment="#", index_col=0))
    solution = mup3d.Solutions(sol)
    solution.set_ic(ic)
    model = mup3d.Mup3d("ddmt", solution, 1, 1, DDMT_NCOL)
    model.set_wd(str(ws))
    model.set_database(os.path.join(databasews, "pht3d_datab.dat"))
    if rate is None:
        model.set_postfix(os.path.join(dataws, "test01_postfix.phqr"))
    else:
        Path(ws).mkdir(parents=True, exist_ok=True)
        model.set_postfix(str(_ddmt_postfix(ws, rate)))
        kin = mup3d.KineticPhases({0: {"Cl": {"formula": "Mg 1.0 Cl 2.0", "m": 1.0, "tol": 1e-10}}})
        kin.set_ic(1)
        model.set_phases(kin)
    model.initialize()
    wellchem = mup3d.ChemStress("wel")
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    wel_spd = [[(0, 0, 0), DDMT_Q]]
    for i in range(len(wel_spd)):
        wel_spd[i].extend(model.wel.data[i])
    build_mf6_1d_injection_model(model, 1, [(DDMT_PERLEN, DDMT_NSTP, 1.0)], "meters", "days", 1, 1, DDMT_NCOL,
                                 DDMT_LX / DDMT_NCOL, 1.0, 0.0, -1.0, wel_spd, [[(0, 0, DDMT_NCOL - 1), 1.0]],
                                 DDMT_TM + DDMT_TI, 1.0, 1.0, DDMT_DISP, 1, 1e-8, np.ones((1, 1, DDMT_NCOL)),
                                 1e-8, 1.0, 100, 300)
    return model


def _add_ist(ws, decay=None):
    """Add an IST package to every GWT model (MST porosity is the total porosity); decay: {model: (k_m, k_im)}"""
    sim = flopy.mf6.MFSimulation.load(sim_ws=str(ws), verbosity_level=0)
    for name in sim.model_names:
        gwt = sim.get_model(name)
        if gwt.model_type != "gwt6":
            continue
        k_m, k_im = {k.lower(): v for k, v in (decay or {}).items()}.get(name.lower(), (None, None))
        for ist in [p for p in gwt.packagelist if p.package_type == "ist"]:
            gwt.remove_package(ist)
        mst_file = gwt.mst.filename
        gwt.remove_package("mst")
        flopy.mf6.ModflowGwtmst(gwt, porosity=DDMT_TM + DDMT_TI, filename=mst_file,
                                **(dict(first_order_decay=True, decay=k_m) if k_m is not None else {}))
        # decay_sorbed: required by MF6 >= 6.8 whenever decay is on (no sorption here, so no effect)
        flopy.mf6.ModflowGwtist(gwt, porosity=DDMT_TM + DDMT_TI, volfrac=DDMT_TI / (DDMT_TM + DDMT_TI),
                                zetaim=DDMT_ZETA, cim=gwt.ic.strt.array, filename=f"{name}.ist",
                                cim_filerecord=f"{name}.cim",
                                **(dict(first_order_decay=True, decay=k_im, decay_sorbed=k_im)
                                   if k_im is not None else {}))
    sim.write_simulation(silent=True)


def _ddmt_reference(src_ws, ws, decay):
    """MF6 alone on a copy of src_ws, with the decay built into IST/MST"""
    import modflowapi
    if Path(ws).exists():
        shutil.rmtree(ws)
    shutil.copytree(src_ws, ws)
    _add_ist(ws, decay=decay)
    mf6 = modflowapi.ModflowApi(str(lib_name), working_directory=str(ws))
    mf6.initialize()
    while mf6.get_current_time() < mf6.get_end_time():
        mf6.update()
    mf6.finalize()


def _ddmt_run(tmp_path, tag, k_m=None, k_im=None, ic_im=1):
    """mf6rtm with IST: mobile chemistry with decay k_m (or none), immobile chemistry with decay k_im"""
    imm = _ddmt_model(tmp_path / f"{tag}_immobile_chem", rate=k_im, ic=ic_im)
    ws = tmp_path / f"{tag}_mf6rtm"
    model = _ddmt_model(ws, rate=k_m)
    _add_ist(ws)
    model.set_ddmt(imm.phreeqcyaml_file)
    model.config.output["output_format"] = "csv"
    model.save_config()
    shutil.copy2(lib_name, ws / f"libmf6{lib_ext}")
    assert model.run(reactive=True)
    return ws


def _outlet(ws, name="Cl"):
    ucn = flopy.utils.HeadFile(Path(ws) / f"{name}.ucn", text="CONCENTRATION")
    times = np.array(ucn.get_times())
    return times, np.array([ucn.get_data(totim=t)[0, 0, -1] for t in times])


def _cim(ws, name="cl"):
    """times and immobile concentrations (ntimes, ncells) from the IST output"""
    cim = flopy.utils.HeadFile(Path(ws) / f"{name}.cim", text="CIM", precision="double")
    times = np.array(cim.get_times())
    return times, np.array([cim.get_data(totim=t).ravel() for t in times])


def _immobile_reacted(ws, k_im, start_mass=0.0):
    """Cl removed in the immobile water, from the MF6 budget and from the rate law on CIM (mol)"""
    lst = flopy.utils.Mf6ListBudget(Path(ws) / "Cl.lst", budgetkey="MASS BUDGET FOR ENTIRE MODEL")
    _, cum = lst.get_dataframes(diff=False)
    transfer = cum["IMMOBILE_DOMAIN_OUT"].iloc[-1] - cum["IMMOBILE_DOMAIN"].iloc[-1]
    times, cim = _cim(ws)
    vol_im = DDMT_TI * DDMT_LX / DDMT_NCOL                     # immobile water per cell (m3)
    dt = np.diff(np.r_[0.0, times])
    from_budget = transfer - (vol_im * cim[-1].sum() - start_mass)
    from_rate = vol_im * np.sum(cim.sum(axis=1) * (np.exp(k_im * dt) - 1.0))  # CIM is written after the reaction
    return from_budget, from_rate


def _max_dev(a, b):
    (ta, ca), (tb, cb) = a, b
    np.testing.assert_allclose(ta, tb)
    return np.max(np.abs(ca - cb)) / np.max(np.abs(cb))


@pytest.mark.slow
def test_ddmt_immobile_decay_vs_mf6_ist(tmp_path):
    """Cl decays only in the immobile water: mf6rtm (second PhreeqcRM) vs MF6 IST with immobile decay"""
    ws = _ddmt_run(tmp_path, "imm", k_im=DDMT_K_IM)
    _ddmt_reference(ws, tmp_path / "imm_ref", {"Cl": (0.0, DDMT_K_IM)})
    _ddmt_reference(ws, tmp_path / "imm_nodecay", {})
    ref, nodecay = _outlet(tmp_path / "imm_ref"), _outlet(tmp_path / "imm_nodecay")
    assert _max_dev(nodecay, ref) > 0.05          # the immobile reaction matters ...
    assert _max_dev(_outlet(ws), ref) < 0.03      # ... and mf6rtm reproduces it
    from_budget, from_rate = _immobile_reacted(ws, DDMT_K_IM)
    assert from_budget == pytest.approx(from_rate, rel=0.01)  # the CIMNEW write-back conserves mass
    sout = pd.read_csv(ws / "sout_immobile.csv")
    assert len(sout) == len(pd.read_csv(ws / "sout.csv"))     # joins on time_d and cell


@pytest.mark.slow
def test_ddmt_both_domains_react_vs_mf6_ist(tmp_path):
    """Cl decays in both waters at different rates: two PhreeqcRM instances vs MF6 MST and IST decay"""
    ws = _ddmt_run(tmp_path, "both", k_m=DDMT_K_M, k_im=DDMT_K_IM)
    _ddmt_reference(ws, tmp_path / "both_ref", {"Cl": (DDMT_K_M, DDMT_K_IM)})
    _ddmt_reference(ws, tmp_path / "both_mobile_only", {"Cl": (DDMT_K_M, 0.0)})
    ref = _outlet(tmp_path / "both_ref")
    assert _max_dev(_outlet(tmp_path / "both_mobile_only"), ref) > 0.05
    assert _max_dev(_outlet(ws), ref) < 0.03


@pytest.mark.slow
def test_ddmt_starting_water_from_immobile_yaml(tmp_path):
    """The immobile YAML sets the starting immobile water: IST CIM (Cl 0) is replaced by solution 2 (Cl 2 mM)"""
    ws = _ddmt_run(tmp_path, "start", ic_im=2)
    _, cim = _cim(ws)
    cl_yaml = 2e-3 * 1000.0                                    # mol/L -> mol/m3
    assert cim[0].min() > 0.5 * cl_yaml    # ~20 % exchanged in the first step; IST CIM alone would give 0



@pytest.mark.slow
def test_ddmt_from_mf6(tmp_path):
    """Transport-first workflow: IST on the tracer GWT is copied per component by from_mf6, then set_ddmt"""
    imm = _ddmt_model(tmp_path / "fm_immobile_chem", rate=DDMT_K_IM)
    sim = build_mf6_1d_transport_first_model(
        str(tmp_path / "fm_src"), "ddmt", 1, [(DDMT_PERLEN, DDMT_NSTP, 1.0)], "meters", "days", 1, 1, DDMT_NCOL,
        DDMT_LX / DDMT_NCOL, 1.0, 0.0, -1.0, [[(0, 0, 0), DDMT_Q, 1.0]], [[(0, 0, DDMT_NCOL - 1), 1.0]],
        DDMT_TM + DDMT_TI, 1.0, 1.0, DDMT_DISP, 1, np.ones((1, 1, DDMT_NCOL)), 1e-8, 1e-8, 1.0, 100, 300)
    flopy.mf6.ModflowGwtist(sim.get_model("tracer"), porosity=DDMT_TM + DDMT_TI,
                            volfrac=DDMT_TI / (DDMT_TM + DDMT_TI), zetaim=DDMT_ZETA, cim=0.0,
                            cim_filerecord="tracer.cim")
    sol = utils.solution_df_to_dict(pd.read_csv(os.path.join(dataws, "test01_solutions.csv"), comment="#", index_col=0))
    solution = mup3d.Solutions(sol)
    solution.set_ic(1)
    model = mup3d.Mup3d.from_mf6(sim, solution, name="ddmt", gwt_name="tracer")
    ws = tmp_path / "fm_mf6rtm"
    model.set_wd(str(ws))
    model.set_database(os.path.join(databasews, "pht3d_datab.dat"))
    model.set_postfix(os.path.join(dataws, "test01_postfix.phqr"))
    model.initialize()
    wellchem = mup3d.ChemStress("wel", type="aux")
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    model.write_simulation()
    model.set_ddmt(imm.phreeqcyaml_file)
    model.config.output["output_format"] = "csv"
    model.save_config()

    written = flopy.mf6.MFSimulation.load(sim_ws=str(ws), verbosity_level=0)
    for component in model.components:
        ist = written.get_model(component).get_package("ist")
        assert ist.zetaim.get_data() == pytest.approx(DDMT_ZETA)
        np.testing.assert_allclose(ist.cim.array.ravel(), np.ravel(model.sconc[component]))

    shutil.copy2(lib_name, ws / f"libmf6{lib_ext}")
    assert model.run(reactive=True)
    _ddmt_reference(ws, tmp_path / "fm_ref", {"Cl": (0.0, DDMT_K_IM)})
    assert _max_dev(_outlet(ws), _outlet(tmp_path / "fm_ref")) < 0.03

if __name__ == '__main__':
    test01()
#     test01_yaml()


# ---------------------------------------------------------------- recirculating column
def _calcite_column(ws, recirculate, nstp, dt=3.0, dispersivity=0.01, scheme="tvd", kinetics=None,
                    rates=None):
    """1 m calcite column of 10 cells; with ``recirculate`` its outflow returns through a reservoir open to air.

    With ``kinetics`` and its RATES block, CO2 enters the reservoir at a rate and only O2 is at equilibrium.
    """
    import warnings

    import phreeqcrm

    nlay, nrow, ncol = 1, 1, 10
    prsity, flow, offset = 0.3, 0.03, 1.0  # one pore volume in 10 d; the offset keeps the charge positive
    solutions = mup3d.Solutions(pd.DataFrame({
        "block": [1, 1, 2, 2], "element": ["Na", "Cl", "Na", "Cl"], "conc": [1e-3] * 4}))
    calcite = mup3d.EquilibriumPhases(pd.DataFrame({"block": [1], "phase": ["Calcite"], "si": [0.0], "m0": [0.1]}), ic=1)
    air = pd.DataFrame({"phase": ["CO2(g)", "O2(g)"], "si": [-3.4, -0.68], "m0": [10.0, 10.0]})
    if kinetics is not None:
        air = air[air["phase"] == "O2(g)"]

    model = mup3d.Mup3d("calcite", solutions, nlay, nrow, ncol)
    model.set_wd(ws)
    model.set_database(os.path.join(databasews, "phreeqc.dat"))
    model.set_charge_offset(offset)
    model.set_equilibrium_phases(calcite)
    if rates is not None:
        os.makedirs(ws, exist_ok=True)
        postfix = os.path.join(ws, "rates.phqr")
        Path(postfix).write_text(rates)
        model.set_postfix(postfix)
    if recirculate:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.set_recirculating_column(inlet="wel", outlet="CHD", volume=0.15, solution=2, phases=air,
                                          kinetics=kinetics)
    model.initialize()
    wellchem = mup3d.ChemStress("wel")
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    build_mf6_1d_injection_model(
        model, 1, [(nstp * dt, nstp, 1.0)], "meters", "days", nlay, nrow, ncol, 0.1, 1.0, 1.0, 0.0,
        [[(0, 0, 0), flow] + list(model.wel.data[0])], [[(0, 0, ncol - 1), 1.0]], prsity, 1.0, 1.0, dispersivity, 0,
        1e-10, np.ones((nlay, nrow, ncol)), 1e-10, 1.0, 100, 300, scheme=scheme)
    assert model.run(libname=lib_name, charge_offset=offset)

    # the answer PHREEQC gives with no transport: the start water with calcite and air at equilibrium
    rm = phreeqcrm.PhreeqcRM(1, 1)
    rm.SetUnitsSolution(2)
    rm.SetUnitsPPassemblage(1)
    rm.SetPorosity([1.0])
    rm.SetScreenOn(False)
    utils.check_phreeqcrm_status(rm, rm.LoadDatabase(os.path.join(databasews, "phreeqc.dat")), "LoadDatabase")
    batch = ("SOLUTION 1\n units mol/kgw\n Na 1e-3\n Cl 1e-3\n"
             "EQUILIBRIUM_PHASES 1\n Calcite 0 0.1\n CO2(g) -3.4 10\n O2(g) -0.68 10\n"
             "SELECTED_OUTPUT 1\n -reset false\n -pH true\n -totals Ca C(4)\nEND\n")
    utils.check_phreeqcrm_status(rm, rm.RunString(True, True, True, batch), "RunString")
    rm.FindComponents()
    utils.check_phreeqcrm_status(rm, rm.InitialPhreeqc2Module([1, 1, -1, -1, -1, -1, -1]), "InitialPhreeqc2Module")
    rm.SetSelectedOutputOn(True)
    utils.check_phreeqcrm_status(rm, rm.RunCells(), "RunCells")
    rm.SetCurrentSelectedOutputUserNumber(1)
    reference = dict(zip(("pH", "Ca", "C"), (float(v) for v in rm.GetSelectedOutput())))
    return model, reference


def test_recirculating_column_calcite_open_to_air(tmp_path):
    """Recirculating column: a calcite column whose outflow returns through a reservoir open to air.

    Reference: PHREEQC alone, same database, one batch equilibrium of the start water with calcite,
    CO2(g) at 10^-3.4 atm and O2(g) (pH 8.22; textbook open-system value 8.3, Appelo and Postma 2005).
    Limits: pH 0.02, Ca and C 1%. Both are at equilibrium with one database, so what is left is how
    close the run is to its end state after 60 turnovers of the loop. Without recirculation the
    column stays at closed-system equilibrium (pH 9.9), which the second run checks.
    """
    nstp = 300
    model, reference = _calcite_column(tmp_path / "loop", recirculate=True, nstp=nstp)
    assert reference["pH"] == pytest.approx(8.3, abs=0.1)

    columns = {"pH": "solution_ph", "Ca": "solution_total_molality_Ca", "C": "solution_total_molality_C(4)"}
    grid = pd.read_csv(os.path.join(model.wd, "sout.csv"))
    reservoir = pd.read_csv(os.path.join(model.wd, "sout_recirculating_column.csv"))
    end = {"reservoir": reservoir.iloc[[-1]], "column": grid[grid["time_d"] == grid["time_d"].max()]}
    assert len(end["column"]) == 10
    for where, rows in end.items():
        np.testing.assert_allclose(rows[columns["pH"]], reference["pH"], atol=0.02, err_msg=f"pH, {where}")
        for name in ("Ca", "C"):
            np.testing.assert_allclose(rows[columns[name]], reference[name], rtol=0.01, err_msg=f"{name}, {where}")

    # MODFLOW 6's own transport budget, for the components the reactions move
    for component in ("Ca", "C"):
        lst = flopy.utils.Mf6ListBudget(Path(model.wd) / f"{component}.lst", budgetkey="MASS BUDGET FOR ENTIRE MODEL")
        incremental, _ = lst.get_dataframes(diff=False)
        assert incremental["PERCENT_DISCREPANCY"].abs().max() < 0.01, component

    # the reservoir's budget: stored changes by what came in, what went out and what reacted
    ledger = pd.read_csv(os.path.join(model.wd, "recirculating_column_budget.csv"))
    for component in ("Ca", "C"):
        rows = ledger[ledger["component"] == component]
        change = (rows["from_column"] - rows["to_column"] + rows["reaction"]).to_numpy()[1:]
        np.testing.assert_allclose(np.diff(rows["stored"]), change, rtol=1e-9, atol=1e-12)
    # carbon only enters the loop from the air, through the reservoir reaction
    assert ledger[ledger["component"] == "C"]["reaction"].sum() > 0.0

    # without the reservoir the column never gets there
    plain, _ = _calcite_column(tmp_path / "plain", recirculate=False, nstp=60)
    grid = pd.read_csv(os.path.join(plain.wd, "sout.csv"))
    last = grid[grid["time_d"] == grid["time_d"].max()]
    assert (last[columns["pH"]] > 9.5).all()
    assert (last[columns["Ca"]] < 0.5 * reference["Ca"]).all()


def _phreeqc_alone(folder, script):
    """Run a script in PHREEQC with no mf6rtm code; return the numbers of its USER_PRINT lines marked @@."""
    import phreeqcrm

    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "reference.pqi")
    Path(path).write_text(script)
    rm = phreeqcrm.PhreeqcRM(1, 1)
    rm.SetScreenOn(False)
    rm.SetFilePrefix(os.path.join(folder, "reference"))
    rm.OpenFiles()
    rm.SetPrintChemistryOn(False, True, False)
    utils.check_phreeqcrm_status(rm, rm.LoadDatabase(os.path.join(databasews, "phreeqc.dat")), "LoadDatabase")
    utils.check_phreeqcrm_status(rm, rm.RunFile(False, True, False, path), "RunFile")
    rm.CloseFiles()
    lines = Path(folder, "reference.chem.txt").read_text().splitlines()
    return np.array([[float(v) for v in line.split("@@")[1].split()] for line in lines if line.strip().startswith("@@")])


def test_recirculating_reservoir_first_order_rate(tmp_path):
    """Recirculating column reservoir alone: a solute that decays at 0.1 per day for 10 days, with no flow.

    References: exp(-kt), and PHREEQC alone with the same rate and database in one batch.
    Limit: 0.01% at every step.
    """
    from mf6rtm.simulation.recirculating_column import ReservoirChemistry

    k, days = 0.1, np.arange(1, 11)
    solution = "SOLUTION 1\n units mol/kgw\n Na 1e-3\n Cl 1e-3\n"
    kinetics = "KINETICS 1\n Halite\n -formula NaCl 1\n -m0 0\n"
    rates = f"RATES\n Halite\n -start\n 10 SAVE -{k}/86400*TOT(\"Cl\")*TOT(\"water\")*TIME\n -end\n"

    phinp = tmp_path / "phinp.dat"
    phinp.write_text(f"{solution}END\n{kinetics}END\n{rates}END\n")
    reservoir = ReservoirChemistry(os.path.join(databasews, "phreeqc.dat"), phinp, solution=1,
                                   kinetics_block=1, volume=0.15)
    chloride = reservoir.components.index("Cl")
    water = reservoir.start_concentrations()
    start = water[chloride]
    left, precipitated = [], []
    for _ in days:
        water = reservoir.react(water, dt=86400.0)
        left.append(water[chloride] / start)
        precipitated.append(reservoir.kinetic_moles()["Halite"])

    script = (f"{rates}{solution}{kinetics} -steps {days[-1] * 86400} in {len(days)} steps\n"
              "INCREMENTAL_REACTIONS true\nUSER_PRINT\n 10 PRINT \"@@\", TOTAL_TIME/86400, TOT(\"Cl\")/1e-3\n"
              "PRINT\n -reset false\n -user_print true\nEND\n")
    batch = _phreeqc_alone(tmp_path / "phreeqc", script)[-len(days):]
    np.testing.assert_allclose(batch[:, 0], days, rtol=1e-6)

    exact = np.exp(-k * days)
    np.testing.assert_allclose(left, exact, rtol=1e-4, err_msg="exp(-kt)")
    np.testing.assert_allclose(left, batch[:, 1], rtol=1e-4, err_msg="PHREEQC batch")
    # what left the water is in the kinetic moles of the whole reservoir, 150 L
    np.testing.assert_allclose(precipitated, 150.0 * start * (1.0 - np.array(left)), rtol=1e-6)


def _reservoir_steady_value(folder, substeps, loss, days=4.0, dt=0.1):
    """Cl of a 6.6 L reservoir fed at 4.5 L/day, as a share of the Cl it is fed, at the end and one step before."""
    from types import SimpleNamespace

    from mf6rtm.simulation.recirculating_column import RecirculatingColumn, ReservoirChemistry

    folder.mkdir()
    (folder / "phinp.dat").write_text(
        "SOLUTION 1\n units mol/kgw\n Na 1e-3\n Cl 1e-3\nEND\nKINETICS 1\n Halite\n -formula NaCl 1\n -m0 0\nEND\n"
        f"RATES\n Halite\n -start\n 10 SAVE -{loss}/86400*TOT(\"Cl\")*TOT(\"water\")*TIME\n -end\nEND\n")
    # no MODFLOW 6: the flows and the feed water are given by hand
    run = SimpleNamespace(wd=folder, ctime=0.0, time_conversion=1.0 / 86400.0, charge_offset=1.0)
    reservoir = RecirculatingColumn(run, {"inlet": "in", "outlet": "out", "volume": 6.6e-3, "solution": 1,
                                          "kinetics_block": 1, "substeps": substeps})
    reservoir.chemistry = ReservoirChemistry(os.path.join(databasews, "phreeqc.dat"), folder / "phinp.dat",
                                             solution=1, kinetics_block=1, volume=6.6e-3)
    reservoir.components = [str(c) for c in reservoir.chemistry.components]
    reservoir._charge = reservoir.components.index("Charge")
    chloride = reservoir.components.index("Cl")
    feed = reservoir._from_phreeqcrm(reservoir.chemistry.start_concentrations())
    reservoir.conc = feed.copy()
    reservoir._start_files()
    shares = []
    for step in range(round(days / dt)):
        run.ctime = step * dt
        reservoir._step = (4.5e-3, feed, 4.5e-3, reservoir.conc.copy(), dt, f"step {step + 1}")
        reservoir.end_step(react=True, dt_react=dt)
        shares.append(reservoir.conc[chloride] / feed[chloride])
    return shares[-1], shares[-2]


def test_recirculating_reservoir_substeps_steady_value(tmp_path):
    """Recirculating column reservoir alone: fed at a constant concentration, with a loss of 10 per day.

    Reference: the exact steady value q / (q + k), with q = 4.5 / 6.6 per day.
    With steps of 0.1 day the split of each step decides the error: 40% low with 1 part, and
    it must be below 5% with 10 parts.
    """
    loss, renewal = 10.0, 4.5 / 6.6
    exact = renewal / (renewal + loss)
    error = {}
    for substeps in (1, 10):
        value, before = _reservoir_steady_value(tmp_path / str(substeps), substeps, loss)
        assert value == pytest.approx(before, rel=1e-6)  # it is steady
        error[substeps] = value / exact - 1.0
        print(f"substeps {substeps}: {value:.5f}, exact {exact:.5f}, error {error[substeps]:.2%}")
    assert error[1] == pytest.approx(-0.40, abs=0.01)
    assert abs(error[10]) < 0.05


def _calcite_loop_in_phreeqc(folder, nstp, rates, dt=3.0):
    """The calcite column and its reservoir in PHREEQC alone; pH, Ca and C(4) per step, outlet and reservoir."""
    ncol, flow, cell_water, volume = 10, 0.03, 0.03, 0.15
    # MODFLOW 6's implicit upstream scheme without dispersion: each cell mixes its old water with
    # the new water of the cell before it. 100 + i is the water of cell i before it reacts.
    courant = flow * dt / cell_water
    old, new = 1.0 / (1.0 + courant), courant / (1.0 + courant)
    taken = flow * dt / volume
    script = [rates, "PRINT\n -reset false\n -user_print true\nUSER_PRINT\n"
              ' 10 PRINT "@@", -LA("H+"), TOT("Ca"), TOT("C(4)")\n'
              f"SOLUTION 0-{ncol}\n units mol/kgw\n Na 1e-3\n Cl 1e-3\n"
              f"EQUILIBRIUM_PHASES 1-{ncol}\n Calcite 0 0.1\n"
              "END\n"]
    # the column starts at equilibrium with calcite, the reservoir (solution 0) as typed
    script += [f"USE solution {i}\nUSE equilibrium_phases {i}\nSAVE solution {i}\nSAVE equilibrium_phases {i}\nEND\n"
               for i in range(1, ncol + 1)]
    step = []
    for i in range(1, ncol + 1):
        before = 0 if i == 1 else 100 + i - 1
        step.append(f"MIX 1\n {i} {old!r}\n {before} {new!r}\nSAVE solution {100 + i}\nEND\n")
    step += [f"USE solution {100 + i}\nUSE equilibrium_phases {i}\n"
             f"SAVE solution {i}\nSAVE equilibrium_phases {i}\nEND\n" for i in range(1, ncol + 1)]
    # the reservoir gets the outlet water before that cell reacts, then reacts over the step
    step.append(f"MIX 1\n 0 {1.0 - taken!r}\n {100 + ncol} {taken!r}\n"
                "EQUILIBRIUM_PHASES 200\n O2(g) -0.68 10\n"
                "KINETICS 200\n CO2(g)\n -formula CO2 1\n -m0 10\n -parms 0.2\n"
                f" -steps {dt * 86400}\nSAVE solution 0\nEND\n")
    rows = _phreeqc_alone(folder, "".join(script + step * nstp))
    per_step = 2 * ncol + 1
    rows = rows[-nstp * per_step:].reshape(nstp, per_step, 3)
    return {"outlet": rows[:, per_step - 2], "reservoir": rows[:, per_step - 1]}


def test_recirculating_column_co2_at_a_rate(tmp_path):
    """Recirculating column: the calcite column, with CO2 entering the reservoir at kLa 0.2 per day.

    Reference: PHREEQC alone, same database, running the whole loop step by step: MIX for the
    transport, KINETICS in the reservoir, then back to the inlet. Compared at every step, at the
    outlet and in the reservoir, because the end state would look right even with a wrong rate.
    Limits: pH 0.002, Ca and C 0.1%. The reference uses the same steps and the same upstream scheme,
    so this checks the rate and the loop, not the transport or the error of long steps.
    """
    nstp = 300
    # exchange with air: kLa * (CO2 at 10^-3.4 atm - CO2 in the water), per kg of water
    rates = ("RATES\n CO2(g)\n -start\n 10 at_air = 10^(LK_PHASE(\"CO2(g)\") - 3.4)\n"
             " 20 SAVE PARM(1)/86400*(at_air - MOL(\"CO2\"))*TOT(\"water\")*TIME\n -end\nEND\n")
    kinetics = pd.DataFrame({"rate": ["CO2(g)"], "m0": [10.0], "formula": ["CO2 1"], "parm1": [0.2]})
    model, _ = _calcite_column(tmp_path / "loop", recirculate=True, nstp=nstp, dispersivity=0.0,
                               scheme="upstream", kinetics=kinetics, rates=rates)
    reference = _calcite_loop_in_phreeqc(tmp_path / "phreeqc", nstp, rates)

    grid = pd.read_csv(os.path.join(model.wd, "sout.csv"))
    run = {"outlet": grid[grid["cell"] == grid["cell"].max()],
           "reservoir": pd.read_csv(os.path.join(model.wd, "sout_recirculating_column.csv"))}
    columns = ["solution_ph", "solution_total_molality_Ca", "solution_total_molality_C(4)"]
    for where, rows in run.items():
        values = rows[rows["time_d"] > 0.0][columns].to_numpy()
        assert values.shape == (nstp, 3), where
        np.testing.assert_allclose(values[:, 0], reference[where][:, 0], atol=0.002, err_msg=f"pH, {where}")
        for i, name in ((1, "Ca"), (2, "C")):
            np.testing.assert_allclose(values[:, i], reference[where][:, i], rtol=0.001, err_msg=f"{name}, {where}")


# O2 enters the reservoir through a fixed surface and is used up in the column
O2_RATES = """RATES
 O2(g)
 -start
 10 at_air = 10^(LK_PHASE("O2(g)") - 0.68)
 20 SAVE PARM(1)/86400/CALC_VALUE("reservoir_volume")*(at_air - MOL("O2"))*TOT("water")*TIME
 -end
 Pyrite
 -start
 10 SAVE PARM(1)/86400*MOL("O2")*TOT("water")*TIME
 -end
SELECTED_OUTPUT 1
 -reset false
USER_PUNCH 1
 -headings O2
 10 PUNCH MOL("O2")
END
"""
# m3 and days: 2 L of pore water in 10 cells, and a reservoir that starts at 6.6 L
O2_NCOL, O2_NSTP, O2_DT = 10, 200, 0.1
O2_VOLUME, O2_FLOW, O2_CELL_WATER = 6.6e-3, 4.5e-3, 2.0e-4
O2_RETURNED, O2_EXCHANGE, O2_USE = 0.97, 0.01, 2.0


def _shrinking_reservoir_by_hand(react_steps, substeps=1):
    """Volume, and O2 in the reservoir and at the outlet as a share of air-saturated water, per step.

    Plain arithmetic: MODFLOW 6's implicit upstream scheme, then the exact answer of each first-order rate.
    With ``substeps`` the reservoir mixes and reacts in that many equal parts of each step.
    """
    courant = O2_FLOW * O2_DT / O2_CELL_WATER
    column, reservoir, volume, waited = np.zeros(O2_NCOL), 0.0, O2_VOLUME, 0.0
    rows = []
    for step in range(1, O2_NSTP + 1):
        before = reservoir
        for i in range(O2_NCOL):
            column[i] = (column[i] + courant * before) / (1.0 + courant)
            before = column[i]
        waited += O2_DT
        gained, taken = O2_RETURNED * O2_FLOW * O2_DT / substeps, O2_FLOW * O2_DT / substeps
        injected = reservoir  # the column takes the water of the start of the step in every part
        for _ in range(substeps):
            reservoir = (volume * reservoir + gained * column[-1] - taken * injected) / (volume + gained - taken)
            volume += gained - taken
            if step in react_steps:
                reservoir = 1.0 + (reservoir - 1.0) * np.exp(-O2_EXCHANGE / volume * waited / substeps)
        if step in react_steps:
            column = column * np.exp(-O2_USE * waited)
            waited = 0.0
        rows.append((volume, reservoir, column[-1]))
    return np.array(rows)


@pytest.mark.parametrize("react_every, substeps", [(1, 1), (3, 1), (1, 10)], ids=["all", "user_timing", "substeps"])
def test_recirculating_column_shrinking_reservoir(tmp_path, react_every, substeps):
    """Recirculating column: the reservoir shrinks from 6.6 to 3.9 L while O2 enters through a fixed surface.

    O2 is used up in the column at 2 per day and 3% of the outflow is not returned. The air exchange
    of 10 L/day reads the reservoir volume, so it speeds up from 1.5 to 2.6 per day.
    Reference: plain arithmetic with the same steps and upstream scheme; only the O2 of
    air-saturated water comes from PHREEQC. It checks the volume, the rates and the loop, not the
    transport or the error of long steps.
    Limits: volume 0.01% at every step, O2 0.5% of the air-saturated value at every reaction step.
    """
    import warnings

    solutions = mup3d.Solutions(pd.DataFrame({
        "block": [1, 1, 2, 2], "element": ["Na", "Cl", "Na", "Cl"], "conc": [1e-3] * 4}))
    pyrite = mup3d.KineticPhases(pd.DataFrame({
        "block": [1], "rate": ["Pyrite"], "m0": [10.0], "formula": ["O2 -1"], "parm1": [O2_USE]}), ic=1)
    exchange = pd.DataFrame({"rate": ["O2(g)"], "m0": [10.0], "formula": ["O2 1"], "parm1": [O2_EXCHANGE]})

    ncol, prsity, delr, offset = O2_NCOL + 1, 0.3, 0.1, 1.0  # the last cell only drains the 3%
    model = mup3d.Mup3d("shrinking", solutions, 1, 1, ncol)
    model.set_wd(tmp_path / "loop")
    model.set_database(os.path.join(databasews, "phreeqc.dat"))
    model.set_charge_offset(offset)
    model.set_phases(pyrite)
    postfix = tmp_path / "rates.phqr"
    postfix.write_text(O2_RATES)
    model.set_postfix(str(postfix))
    # mf6rtm always reacts at step 1
    react_steps = [s for s in range(1, O2_NSTP + 1) if s == 1 or s % react_every == 0]
    if react_every > 1:
        model.set_config(reactive={"timing": "user", "tsteps": [[1, s] for s in react_steps]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.set_recirculating_column(inlet="wel", outlet="wel-out", volume=O2_VOLUME, solution=2,
                                      kinetics=exchange, substeps=substeps)
    model.initialize()
    wellchem = mup3d.ChemStress("wel")
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    sim = build_mf6_1d_injection_model(
        model, 1, [(O2_NSTP * O2_DT, O2_NSTP, 1.0)], "meters", "days", 1, 1, ncol, delr,
        O2_CELL_WATER / (delr * prsity), 1.0, 0.0, [[(0, 0, 0), O2_FLOW] + list(model.wel.data[0])],
        [[(0, 0, ncol - 1), 1.0]], prsity, 1.0, 1.0, 0.0, 0, 1e-10, np.ones((1, 1, ncol)), 1e-10, 1.0, 100, 300,
        scheme="upstream")
    # MODFLOW 6 ignores a well in a constant-head cell, so the outlet is the cell before it
    flopy.mf6.ModflowGwfwel(sim.get_model("gwf"), pname="wel-out", filename="gwf.welout",
                            stress_period_data=[[(0, 0, O2_NCOL - 1), -O2_RETURNED * O2_FLOW]])
    sim.write_simulation(silent=True)
    assert model.run(libname=lib_name, charge_offset=offset)

    saturated = _phreeqc_alone(tmp_path / "phreeqc", (
        "SOLUTION 1\n units mol/kgw\n Na 1e-3\n Cl 1e-3\nEQUILIBRIUM_PHASES 1\n O2(g) -0.68 10\n"
        "USER_PRINT\n 10 PRINT \"@@\", MOL(\"O2\")\nPRINT\n -reset false\n -user_print true\nEND\n"))[-1, 0]
    reference = _shrinking_reservoir_by_hand(react_steps, substeps)
    assert reference[-1, 0] == pytest.approx(3.9e-3, rel=1e-9)

    ledger = pd.read_csv(os.path.join(model.wd, "recirculating_column_budget.csv"))
    volume = ledger[ledger["component"] == "O"]["volume"].to_numpy()
    np.testing.assert_allclose(volume, reference[:, 0], rtol=1e-4, err_msg="volume")

    # the output holds new values at reaction steps only
    rows = np.array(react_steps) - 1
    reservoir = pd.read_csv(os.path.join(model.wd, "sout_recirculating_column.csv"))["O2"].to_numpy()
    grid = pd.read_csv(os.path.join(model.wd, "sout.csv"))
    outlet = grid[grid["cell"] == O2_NCOL]["O2"].to_numpy()[-O2_NSTP:][rows]
    for i, (name, values) in enumerate({"reservoir": reservoir, "outlet": outlet}.items(), start=1):
        print(f"O2, {name}: at most {np.abs(values / saturated - reference[rows, i]).max():.4%} of saturated off")
        np.testing.assert_allclose(values / saturated, reference[rows, i], rtol=0, atol=0.005, err_msg=f"O2, {name}")
