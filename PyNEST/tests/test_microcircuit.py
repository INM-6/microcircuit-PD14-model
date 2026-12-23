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
import json
import os
import warnings

import nest
import numpy as np
import pytest

## import model implementation
import microcircuit
from microcircuit import helpers
from microcircuit.model import Model

## import parameter definitions
from microcircuit.parameter_definitions import Parameters

## statistics of truncated, discretized delay distributions
from test_delay_distributions import (
    NUM_SE,
    chisquare_pvalue,
    expected_moments,
    expected_pmf,
)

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


def run_and_evaluate(data_path, rec_dev, scaling, **kwargs):
    """Runs a short simulation, evaluates it, stores the metadata and returns the model.

    Further keyword arguments are passed to ``Parameters``.
    """

    params = Parameters(
        data_path=data_path,
        rec_dev=rec_dev,
        N_scaling=scaling,
        K_scaling=scaling,
        t_sim=100.0,
        print_time=False,
        **kwargs,
    )

    model = Model(params)
    model.create_nodes()
    model.connect()
    model.simulate(params.t_sim)
    model.evaluate([0.0, params.t_sim], [0.0, params.t_sim])
    model.store_metadata()

    return model


def recorder_node_ids(data_path, label):
    """Returns the node IDs of the recorders whose output files are in ``data_path``.

    NEST names the files ``<label>-<node_id>-<vp>.dat``.
    """

    return sorted({int(path.name.split("-")[-2]) for path in data_path.glob(f"{label}-*.dat")})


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


@pytest.mark.parametrize(
    "rec_dev, devices",
    [
        (["spike_recorder"], "spike_recorders"),
        (["spike_recorder", "voltmeter"], "voltmeters"),
    ],
)
def test_old_recorder_files_are_removed(tmp_path, rec_dev, devices):
    """Recorder files of an earlier run with a different network size are removed (issue #100).

    The recorders of the second run have different node IDs, so their files do not overwrite those
    of the first run. Without removing the old files, evaluating the second run fails.
    """

    label = devices[:-1]
    first = run_and_evaluate(tmp_path, rec_dev=rec_dev, scaling=0.05)
    first_ids = getattr(first, devices).tolist()
    assert recorder_node_ids(tmp_path, label) == first_ids

    (tmp_path / "raster_plot.png").unlink()
    second = run_and_evaluate(tmp_path, rec_dev=rec_dev, scaling=0.1)
    second_ids = getattr(second, devices).tolist()

    assert set(first_ids).isdisjoint(second_ids)
    assert recorder_node_ids(tmp_path, label) == second_ids
    assert len(second_ids) == second.params.num_pops
    assert (tmp_path / "raster_plot.png").is_file()


def test_old_recorder_files_are_kept_without_overwrite(tmp_path):
    """With ``overwrite_files=False``, old recorder files are kept and an error is raised."""

    run_and_evaluate(tmp_path, rec_dev=["spike_recorder"], scaling=0.05)
    old_files = sorted(tmp_path.glob("spike_recorder-*.dat"))

    with pytest.raises(FileExistsError, match="overwrite_files=True"):
        Model(Parameters(data_path=tmp_path, overwrite_files=False, print_time=False))

    assert sorted(tmp_path.glob("spike_recorder-*.dat")) == old_files


def test_removing_old_recorder_files_keeps_other_files(tmp_path):
    """Only recorder output files are removed from an existing data directory."""

    recorder_files = [tmp_path / "spike_recorder-1-0.dat", tmp_path / "voltmeter-2-0.dat"]
    other_files = [
        tmp_path / "spike_recorder.txt",
        tmp_path / "spike_recorder-1-0.dat.bak",
        tmp_path / "my_spike_recorder-1-0.dat",
        tmp_path / "population_nodeids.dat",
        tmp_path / "notes.txt",
    ]
    for path in recorder_files + other_files:
        path.write_text("")

    Model(Parameters(data_path=tmp_path, print_time=False))

    assert not any(path.exists() for path in recorder_files)
    assert all(path.is_file() for path in other_files)


@pytest.mark.parametrize(
    "state, overwrite_files",
    [
        ("new", True),
        ("empty", True),
        ("old_files", True),
        ("new", False),
        ("empty", False),
    ],
)
def test_all_ranks_reach_barrier_after_removing_old_files(
    tmp_path, monkeypatch, state, overwrite_files
):
    """The MPI barrier after removing (or checking for) old recorder files is reached whether or
    not the data directory existed, and whatever the value of ``overwrite_files``.

    Whether the directory existed is decided by each rank separately; under MPI, another rank may
    have created it already. If the barrier depended on it, some ranks could wait at the barrier
    while others skip it, and the simulation would hang.

    With ``overwrite_files=False``, the barrier keeps a fast rank from creating new recorder files
    before a slow rank has checked for old ones; the slow rank would otherwise raise a
    ``FileExistsError`` alone. (With old files present, all ranks raise before the barrier; see
    ``test_old_recorder_files_are_kept_without_overwrite``.)
    """

    data_path = tmp_path / "data"
    if state != "new":
        data_path.mkdir()
    if state == "old_files":
        (data_path / "spike_recorder-1-0.dat").write_text("")

    calls = []

    class NestSpy:
        """Forwards to ``nest``, but counts the calls of ``SyncProcesses()``.

        ``nest`` does not allow setting its attributes, so the module is replaced instead.
        """

        def __getattr__(self, name):
            return getattr(nest, name)

        def SyncProcesses(self):
            calls.append(True)
            nest.SyncProcesses()

    monkeypatch.setattr(microcircuit.model, "nest", NestSpy())

    Model(Parameters(data_path=data_path, overwrite_files=overwrite_files, print_time=False))

    assert len(calls) == 1
    assert list(data_path.glob("spike_recorder-*.dat")) == []


def test_get_recorder_files_matches_nest_file_names(tmp_path):
    """Only files ``<label>-*.dat`` are recorder files; a label with a node ID is not a prefix."""

    recorder_files = ["spike_recorder-77170-0.dat", "spike_recorder-77170-1.dat"]
    other_recorder_files = ["spike_recorder-771701-0.dat", "voltmeter-77170-0.dat"]
    other_files = [
        "spike_recorder.dat",
        "spike_recorder_old.dat",
        "spike_recorder-77170-0.dat.bak",
        "my_spike_recorder-77170-0.dat",
        "population_nodeids.dat",
    ]
    for name in recorder_files + other_recorder_files + other_files:
        (tmp_path / name).write_text("")

    assert helpers.get_recorder_files(tmp_path, "spike_recorder") == sorted(
        recorder_files + ["spike_recorder-771701-0.dat"]
    )
    assert helpers.get_recorder_files(tmp_path, "spike_recorder-77170") == recorder_files
    assert helpers.get_data_file_list(tmp_path, "spike_recorder-77170") == recorder_files


def test_evaluation_ignores_files_kept_by_clean_up(tmp_path):
    """Files that the clean-up of recorder files leaves in place are not read in the evaluation.

    Clean-up and evaluation use the same file name pattern, so a file such as
    ``spike_recorder.dat`` neither is deleted nor breaks the evaluation.
    """

    decoys = [
        tmp_path / "spike_recorder.dat",
        tmp_path / "spike_recorder_old.dat",
        tmp_path / "spike_recorder_notes.txt",
    ]
    for path in decoys:
        path.write_text("not a recorder file\n")

    model = run_and_evaluate(tmp_path, rec_dev=["spike_recorder"], scaling=0.05)

    assert all(path.is_file() for path in decoys)
    assert recorder_node_ids(tmp_path, "spike_recorder") == model.spike_recorders.tolist()
    assert (tmp_path / "raster_plot.png").is_file()
    assert (tmp_path / "box_plot.png").is_file()


@pytest.mark.parametrize(
    "cv_field, delay_distribution",
    [
        ("weight_cv", "truncated_normal"),
        ("delay_cv", "truncated_normal"),
        ("delay_cv", "lognormal"),
        ("delay_th_cv", "truncated_normal"),
    ],
)
def test_connect_with_zero_cv(tmp_path, cv_field, delay_distribution):
    """A coefficient of variation of 0 gives homogeneous weights or delays (also on NEST <= 3.10)."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        K_scaling=0.05,
        thalamic_input=True,
        print_time=False,
        delay_distribution=delay_distribution,
        **{cv_field: 0.0},
    )

    model = Model(params)
    model.create_nodes()
    model.connect()

    synapse_property = "weight" if cv_field == "weight_cv" else "delay"
    # L4E (index 2) receives both recurrent and thalamic input; weight_cv applies to both,
    # delay_cv only to the recurrent and delay_th_cv only to the thalamic connections
    sources = {
        "weight_cv": [model.pops[0], model.thalamic_population],
        "delay_cv": [model.pops[0]],
        "delay_th_cv": [model.thalamic_population],
    }[cv_field]
    for source in sources:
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


###############################################################################
## neuron and synapse models

HPC_NEURON_AVAILABLE = "iaf_psc_exp_hpc" in nest.node_models


@pytest.mark.parametrize("synapse_model", ["static_synapse_hpc", "static_synapse"])
def test_synapse_model_is_used_for_all_inputs(tmp_path, synapse_model):
    """The selected synapse model is used for the recurrent, Poisson background and thalamic
    connections, i.e., for all connections onto the cortical populations."""

    params = Parameters(
        data_path=tmp_path,
        rec_dev=[],
        N_scaling=0.05,
        K_scaling=0.05,
        CC_type="poisson",
        thalamic_input=True,
        print_time=False,
        synapse_model=synapse_model,
    )

    model = Model(params)
    model.create_nodes()
    model.connect()

    sources = {
        "recurrent": model.pops[0],
        "poisson_bg": model.poisson_bg_input,
        "thalamic": model.thalamic_population,
    }
    for name, source in sources.items():
        # L4E (index 2) receives input from all three sources
        conns = nest.GetConnections(source=source, target=model.pops[2])
        assert len(conns) > 0, name
        assert set(conns.get("synapse_model")) == {synapse_model}, name


def _nest_without(attribute, model_name):
    """Returns a proxy of ``nest`` whose ``attribute`` (``node_models`` or ``synapse_models``)
    lacks ``model_name``.

    ``nest`` does not allow setting its attributes, so the module is replaced instead.
    """

    class NestProxy:
        def __getattr__(self, name):
            value = getattr(nest, name)
            if name == attribute:
                return tuple(m for m in value if m != model_name)
            return value

    return NestProxy()


@pytest.mark.parametrize(
    ("attribute", "field_name", "model_name"),
    [
        ("node_models", "neuron_model", "iaf_psc_exp_hpc"),
        ("synapse_models", "synapse_model", "static_synapse_hpc"),
    ],
)
def test_unavailable_model_raises(tmp_path, monkeypatch, attribute, field_name, model_name):
    """A clear error is raised before the network is built if a selected model is not
    available in the installed NEST."""

    monkeypatch.setattr(microcircuit.model, "nest", _nest_without(attribute, model_name))

    params = Parameters(data_path=tmp_path, print_time=False, **{field_name: model_name})

    with pytest.raises(ValueError, match=model_name):
        Model(params)


@pytest.mark.parametrize(
    ("neuron_model", "synapse_model"),
    [
        ("iaf_psc_exp", "static_synapse_hpc"),
        ("iaf_psc_exp", "static_synapse"),
        pytest.param(
            "iaf_psc_exp_hpc",
            "static_synapse_hpc",
            marks=pytest.mark.skipif(
                not HPC_NEURON_AVAILABLE,
                reason="iaf_psc_exp_hpc is not available in the installed NEST",
            ),
        ),
        pytest.param(
            "iaf_psc_exp_hpc",
            "static_synapse",
            marks=pytest.mark.skipif(
                not HPC_NEURON_AVAILABLE,
                reason="iaf_psc_exp_hpc is not available in the installed NEST",
            ),
        ),
    ],
)
def test_simulation_with_neuron_and_synapse_model(tmp_path, neuron_model, synapse_model):
    """The model can be built and simulated with each combination of neuron and synapse model."""

    model = run_and_evaluate(
        tmp_path,
        rec_dev=["spike_recorder"],
        scaling=0.05,
        thalamic_input=True,
        neuron_model=neuron_model,
        synapse_model=synapse_model,
    )

    for pop in model.pops:
        assert set(np.atleast_1d(pop.get("model"))) == {neuron_model}


###############################################################################
## delay distributions of the recurrent connections

DELAY_DISTRIBUTIONS = ["truncated_normal", "lognormal", "exponential"]

# population indices (see Parameters.populations)
L4E, L4I = 2, 3


def delay_params(tmp_path, delay_distribution, **kwargs):
    """Small-scale parameters with thalamic input and the given delay distribution."""

    # the exponential with the default delay_cv warns; that is tested separately
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Parameters(
            data_path=tmp_path,
            rec_dev=[],
            N_scaling=0.05,
            K_scaling=0.05,
            thalamic_input=True,
            print_time=False,
            rng_seed=1234,
            delay_distribution=delay_distribution,
            **kwargs,
        )


def connected_model(params):
    model = Model(params)
    model.create_nodes()
    model.connect()
    return model


def get_delays(source, target=None):
    if target is None:
        conns = nest.GetConnections(source=source)
    else:
        conns = nest.GetConnections(source=source, target=target)
    return np.array(conns.get("delay"))


def assert_delay_statistics(d, distribution, mean, cv):
    """
    Mean, standard deviation and histogram of the delays `d` match those of the given
    distribution, truncated at h/2 and rounded to the grid.
    """

    delays, pmf = expected_pmf(distribution, mean, cv)
    m, sd, m4 = expected_moments(delays, pmf)
    n = len(d)

    assert abs(d.mean() - m) < NUM_SE * sd / np.sqrt(n)
    assert abs(d.std() - sd) < NUM_SE * np.sqrt((m4 - sd**4) / n) / (2.0 * sd)
    assert chisquare_pvalue(d, delays, pmf) > 1e-3


@pytest.mark.parametrize("delay_distribution", DELAY_DISTRIBUTIONS)
def test_simulation_with_delay_distribution(tmp_path, delay_distribution):
    """The model can be built and simulated with each type of delay distribution."""

    if delay_distribution == "exponential":
        # the default delay_cv (0.5) is ignored for exponentially distributed delays
        with pytest.warns(UserWarning, match="delay_cv"):
            Parameters(delay_distribution=delay_distribution)

    params = delay_params(tmp_path, delay_distribution)
    model = connected_model(params)
    model.simulate(50.0)


@pytest.mark.parametrize("delay_distribution", DELAY_DISTRIBUTIONS)
def test_recurrent_delays_follow_distribution(tmp_path, delay_distribution):
    """
    Recurrent delays follow the chosen distribution with the population-specific
    mean delays (excitatory: L4E -> L4E, inhibitory: L4I -> L4E).
    """

    params = delay_params(tmp_path, delay_distribution)
    model = connected_model(params)

    d_exc = get_delays(model.pops[L4E], model.pops[L4E])
    d_inh = get_delays(model.pops[L4I], model.pops[L4E])

    assert d_exc.mean() > d_inh.mean()
    assert_delay_statistics(d_exc, delay_distribution, params.delay_exc_mean, params.delay_cv)
    assert_delay_statistics(d_inh, delay_distribution, params.delay_inh_mean, params.delay_cv)


@pytest.mark.parametrize("delay_distribution", ["lognormal", "exponential"])
def test_thalamic_delays_are_unaffected(tmp_path, delay_distribution):
    """
    Thalamocortical delays keep their truncated normal distribution with CV `delay_th_cv`,
    whatever the type of distribution and the CV of the recurrent delays. (Compared statistically: the recurrent draws advance
    the random number streams, so individual thalamic delays differ between types.)
    """

    # delay_cv and delay_th_cv differ, so the test also checks that the thalamic delays use
    # delay_th_cv
    params = delay_params(tmp_path, delay_distribution, delay_cv=1.0, delay_th_cv=0.3)
    model = connected_model(params)

    d_th = get_delays(model.thalamic_population)
    d_rec = get_delays(model.pops[L4E], model.pops[L4E])

    assert_delay_statistics(d_th, "truncated_normal", params.delay_th_mean, params.delay_th_cv)
    assert_delay_statistics(d_rec, delay_distribution, params.delay_exc_mean, params.delay_cv)


def test_delay_distribution_is_stored_in_metadata(tmp_path):
    params = delay_params(tmp_path, "lognormal")
    model = connected_model(params)
    model.store_metadata()

    with open(tmp_path / "params.json") as f:
        assert json.load(f)["delay_distribution"] == "lognormal"


def test_store_metadata_records_packages_of_running_interpreter(tmp_path):
    """requirements.txt lists the packages of the running interpreter, also for a
    data path containing a space and without a ``pip`` executable on ``PATH``."""
    from importlib import metadata

    data_path = tmp_path / "data with space"
    data_path.mkdir()
    params = Parameters(store_metadata=True, data_path=data_path)
    model = Model(params)
    model.pops, model.spike_recorders = [], []

    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = ""
    try:
        model.store_metadata()
    finally:
        os.environ["PATH"] = old_path

    requirements = (data_path / "requirements.txt").read_text().splitlines()
    assert f"numpy=={metadata.version('numpy')}" in requirements
    assert f"pydantic=={metadata.version('pydantic')}" in requirements
    assert not (tmp_path / "data").exists()


if __name__ == "__main__":
    test_simulation()
