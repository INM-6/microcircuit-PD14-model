# -*- coding: utf-8 -*-
#
# test_microcircuit.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Unit test including network creation, connection and simulation.
"""

#####################
import nest
import pytest

## import model implementation
import microcircuit
from microcircuit.model import Model

## import parameter definitions
from microcircuit.parameter_definitions import Parameters

#####################


def test_simulation():

    params = Parameters()

    ## set scaling factor of simulation
    scaling_factor = 0.2
    params.N_scaling = scaling_factor
    params.K_scaling = scaling_factor

    ## set simulation time
    params.t_sim = 100.0

    def run_simulation():

        ## create instance of the model
        model = Model(params)

        ## create all nodes (neurons, devices)
        model.create_nodes()

        ## connect nework
        model.connect()

        ## simulation
        model.simulate(params.t_sim)

        return not None

    try:
        result = run_simulation()

    except Exception as e:
        pytest.fail(f"Simulation raised an exception: {e}")

    assert result is not None

    print("======================================")
    print("")
    print("Test passed")
    print("")
    print("microcircuit.simulate() runs correctly")
    print("")
    print("======================================")


def run_and_evaluate(data_path, rec_dev, scaling):
    """Runs a short simulation, evaluates it and stores the metadata."""

    params = Parameters(
        data_path=data_path,
        rec_dev=rec_dev,
        N_scaling=scaling,
        K_scaling=scaling,
        t_sim=100.0,
        print_time=False,
    )

    model = Model(params)
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)
    model.evaluate([0.0, params.t_sim], [0.0, params.t_sim])
    model.store_metadata()


def test_evaluate_without_spike_recorder(tmp_path):
    """Evaluation is skipped, but metadata is stored, if no spike recorder was used."""

    run_and_evaluate(tmp_path, rec_dev=[], scaling=0.05)

    assert not (tmp_path / "raster_plot.png").exists()
    assert not (tmp_path / "box_plot.png").exists()
    assert (tmp_path / "params.json").is_file()


def test_evaluate_with_spike_recorder(tmp_path):
    """Evaluation creates the raster plot and the box plot if a spike recorder was used."""

    run_and_evaluate(tmp_path, rec_dev=["spike_recorder"], scaling=0.1)

    assert (tmp_path / "raster_plot.png").is_file()
    assert (tmp_path / "box_plot.png").is_file()


def test_nested_data_path_is_created(tmp_path):
    """Missing parent directories of `data_path` are created."""

    data_path = tmp_path / "parent" / "data"
    Model(Parameters(data_path=data_path, print_time=False))

    assert data_path.is_dir()


@pytest.mark.parametrize("cv_field", ["weight_cv", "delay_cv"])
def test_connect_with_zero_cv(tmp_path, cv_field):
    """A coefficient of variation of 0 gives homogeneous weights or delays (also on NEST <= 3.10)."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        K_scaling=0.05,
        thalamic_input=True,
        print_time=False,
        **{cv_field: 0.0},
    )

    model = Model(params)
    model.create_nodes()
    model.connect()

    synapse_property = "weight" if cv_field == "weight_cv" else "delay"
    # L4E (index 2) receives both recurrent and thalamic input
    for source in [model.pops[0], model.thalamic_population]:
        conns = nest.GetConnections(source=source, target=model.pops[2])
        assert len(conns) > 0
        assert len(set(conns.get(synapse_property))) == 1


@pytest.mark.parametrize(
    "V0_params",
    [
        {"V0_type": "original", "V0_std_original": 0.0},
        {"V0_type": "optimized", "V0_std_optimized": (0.0,) * 8},
    ],
)
def test_create_with_zero_V0_std(tmp_path, V0_params):
    """A standard deviation of 0 gives homogeneous initial membrane potentials (also on NEST <= 3.10)."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        print_time=False,
        **V0_params,
    )

    model = Model(params)
    model.create_nodes()

    for pop in model.pops:
        assert len(set(pop.get("V_m"))) == 1


def test_run_from_yaml(tmp_path):
    """`microcircuit.run()` accepts a YAML file, runs all phases and returns the timers."""

    params_file = tmp_path / "params.yaml"
    params_file.write_text(
        "N_scaling: 0.1\n"
        "K_scaling: 0.1\n"
        "t_presim: 100.0\n"
        "t_sim: 100.0\n"
        "print_time: false\n"
        f"data_path: {tmp_path / 'data'}\n"
    )

    timers = microcircuit.run(params_file)

    for phase in ["initialize", "create", "connect", "presimulate", "simulate", "evaluate", "total"]:
        assert timers[phase] >= 0.0
    assert timers["real_time_factor"] > 0.0
    assert timers["memory"] > 0.0
    assert (tmp_path / "data" / "params.json").is_file()
    assert (tmp_path / "data" / "raster_plot.png").is_file()


if __name__ == "__main__":
    test_simulation()
