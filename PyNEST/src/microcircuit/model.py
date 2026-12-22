# -*- coding: utf-8 -*-
#
# model.py
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""PyNEST implementation of microcircuit-PD14-model
-------------------------------------------------------

Main file of the microcircuit defining the ``Model`` class with functions to build and simulate the network.
"""

import warnings
from importlib import metadata

import nest
import numpy as np

from microcircuit import helpers


def _write_requirements(path):
    """Write ``name==version`` of every distribution installed for the running interpreter.

    Unlike ``pip freeze`` called through the shell, this records the environment that
    runs the simulation even when the ``pip`` found on ``PATH`` belongs to another
    interpreter or is missing (e.g. in environments created by ``uv``), and it does
    not depend on shell quoting of ``path``.
    """
    names = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            names.setdefault(name.lower(), f"{name}=={dist.version}")
    path.write_text("".join(f"{line}\n" for _, line in sorted(names.items())))


# labels (file name prefixes) of the recording devices created in
# Model._create_recording_devices(); used to find output files of earlier runs
RECORDER_LABELS = ("spike_recorder", "voltmeter")


def _normal(mean, std):
    """
    Returns a NEST parameter drawing from a normal distribution with the given mean
    and standard deviation, or a constant parameter with value `mean` if std is 0.

    The case distinction is needed because `nest.random.normal()` requires std > 0
    up to NEST 3.10. Returning a NEST parameter in both cases allows wrapping the
    result in `nest.math.redraw()` for truncated distributions.
    """

    if std == 0:
        return nest.CreateParameter("constant", {"value": mean})
    return nest.random.normal(mean=mean, std=std)


def _delay_distribution_params(distribution, mean, cv):
    """
    Maps the mean and the coefficient of variation of a delay distribution to the native
    parameters of the respective NEST distribution.

    Mean and coefficient of variation refer to the untruncated distribution. This is the only
    place where this mapping is defined.

    Parameters
    ----------
    distribution: str
        Type of delay distribution ('truncated_normal', 'lognormal' or 'exponential').
    mean: float
        Mean delay (in ms) of the untruncated distribution.
    cv: float
        Coefficient of variation of the untruncated distribution. Ignored for 'exponential',
        which has a fixed coefficient of variation of 1.

    Returns
    -------
    dict
        'truncated_normal': {'mean', 'std'} of the normal distribution.
        'lognormal': {'mean', 'std'} of the underlying normal distribution, as expected by
        `nest.random.lognormal()`.
        'exponential': {'beta'}, the scale (= mean) of the exponential distribution.
    """

    if distribution == "truncated_normal":
        return {"mean": mean, "std": mean * cv}
    if distribution == "lognormal":
        sigma2 = np.log1p(cv**2)
        return {"mean": np.log(mean) - sigma2 / 2, "std": np.sqrt(sigma2)}
    if distribution == "exponential":
        return {"beta": mean}
    raise ValueError(
        f"Unknown delay distribution '{distribution}'. "
        "Choose 'truncated_normal', 'lognormal' or 'exponential'."
    )


def _delay_distribution(distribution, mean, cv):
    """
    Returns a NEST parameter drawing delays from the given type of distribution with the given
    mean and coefficient of variation (both referring to the untruncated distribution).

    For 'truncated_normal' and 'lognormal' with cv == 0, a constant parameter with value
    `mean` is returned. 'exponential' always draws and ignores `cv`. Truncation is left to
    the caller (`nest.math.redraw()`).
    """

    params = _delay_distribution_params(distribution, mean, cv)

    if distribution == "truncated_normal":
        return _normal(**params)
    if distribution == "lognormal":
        if params["std"] == 0:
            return nest.CreateParameter("constant", {"value": mean})
        return nest.random.lognormal(**params)
    return nest.random.exponential(**params)


class Model:
    """
    Model class for the microcircuit.

    Model instances are equipped with model parameters given by an instance of the `Parameters` class
    (see: `parameter_definitions.py`), as well as with functions to create and connect the network, to simulate the model,
    and to evaluate the resulting spike data.

    Instantiating a Model object initializes the NEST kernel;
    all derived parameters are available as computed fields on `params`.

    Parameters
    ----------
    params: Parameters
        Object containing all model parameters.
    """

    def __init__(self, params):

        self.params = params

        self._create_data_directory()

        # initialize the NEST kernel
        self._setup_nest()

    def create_nodes(self):
        """Creates all network nodes.

        Neuronal populations and recording and stimulation devices are created.
        """

        self._create_neuronal_populations()
        self._create_recording_devices()
        self._create_poisson_bg_input()
        self._create_dc_stim_input()
        self._create_thalamic_stim_input()

    def connect(self):
        """Connects the network.

        Recurrent connections among neurons of the neuronal populations are established,
        and recording and stimulation devices are connected.
        This also triggers the construction of the presynaptic connection infrastructure.
        """

        self._connect_neuronal_populations()

        self._connect_recording_devices()
        self._connect_poisson_bg_input()
        self._connect_dc_stim_input()
        self._connect_thalamic_stim_input()

        # trigger construction of the presynaptic connection infrastructure here,
        # so that it counts as part of connecting rather than of the first nest.Simulate() call
        nest.Prepare()
        nest.Cleanup()

    def store_metadata(self):
        """Stores parameters, node ids and package versions in the data directory."""

        if not self.params.store_metadata or nest.Rank() != 0:
            return

        print()
        print("####################################################################")
        print()
        print(f"Storing simulation metadata to {self.params.data_path}")
        print()
        print("####################################################################")
        print()

        # parameters (primary + derived, in one snapshot)
        helpers.dict2json(self.params.model_dump(), self.params.data_path / "params.json")

        # nodes (populations, readout neurons, recording/stimulus devices)
        nodes = {}
        for i, pop in enumerate(self.pops):
            pop_name = self.params.populations[i]
            nodes[str(pop_name)] = pop.tolist()

        if "spike_recorder" in self.params.rec_dev:
            for i, spike_recorder in enumerate(self.spike_recorders):
                pop_name = self.params.populations[i]
                nodes[f"spike_recorder_{pop_name}"] = spike_recorder.tolist()

        helpers.dict2json(nodes, self.params.data_path / "nodes.json")

        # python packages and versions of the running interpreter
        _write_requirements(self.params.data_path / "requirements.txt")

        # store system metadata
        # os.system('cd %s; gathermetadata system_metadata' % self.params.data_path)

    def simulate(self, t_sim):
        """Simulates the microcircuit.

        Parameters
        ----------
        t_sim
            Simulation time (in ms).
        """

        helpers.message(f"Simulating {t_sim} ms.")

        nest.Simulate(t_sim)

    def evaluate(self, raster_plot_interval, firing_rates_interval):
        """Displays simulation results.
        Creates a spike raster plot.
        Calculates the firing rate of each population and displays them as a box plot.
        Does nothing if ``spike_recorder`` is not in ``params.rec_dev``.

        Parameters
        ----------
        raster_plot_interval
            Times (in ms) to start and stop loading spike times for raster plot (included).
        firing_rates_interval
            Times (in ms) to start and stop loading spike
            times for computing firing rates (included).

        Returns
        -------
            None
        """

        if nest.Rank() != 0:
            return

        if "spike_recorder" not in self.params.rec_dev:
            print("No spike recorder in rec_dev, skipping evaluation.")
            return

        print(f"Interval to plot spikes: {raster_plot_interval} ms")
        helpers.plot_raster(
            self.params.data_path,
            "spike_recorder",
            raster_plot_interval[0],
            raster_plot_interval[1],
            self.params.N_scaling,
        )

        print(f"Interval to compute firing rates: {firing_rates_interval} ms")
        helpers.firing_rates(
            self.params.data_path,
            "spike_recorder",
            firing_rates_interval[0],
            firing_rates_interval[1],
        )
        helpers.boxplot_firing_rates(self.params.data_path, self.params.populations)

    def _create_data_directory(self):
        """
        Creates the directory for the simulation data, including missing parent directories,
        if it does not exist.

        All MPI ranks create the directory, so that none of them writes to it before it exists.

        Output files of recording devices from earlier runs (``spike_recorder-*.dat``,
        ``voltmeter-*.dat``) are removed. NEST names these files after
        the node IDs of the devices, which change with the network size, so a new run does not
        necessarily overwrite them. Left in place, they would be mixed with the data of the new
        run during the evaluation. The files are deleted only if ``params.overwrite_files`` is
        ``True``; otherwise a ``FileExistsError`` is raised. Other files are left alone.

        The removal runs on every call, also for a newly created (empty) directory, where it finds
        nothing. It ends with a barrier for all MPI ranks, and whether the directory existed is
        decided by each rank separately: another rank may have created it already. Making the
        removal depend on ``existed`` would let some ranks wait at the barrier while others skip it.
        """

        data_path = self.params.data_path
        existed = data_path.is_dir()
        data_path.mkdir(parents=True, exist_ok=True)

        if existed:
            parts = [f"Data directory {data_path} already existed."]
            if self.params.overwrite_files:
                parts.append("Old data will be overwritten.")
        else:
            parts = [f"Data directory {data_path} has been created."]
        helpers.message(" ".join(parts))

        # Not conditional on `existed`: all ranks must reach the barrier in this call.
        self._remove_old_recorder_files()

        helpers.message("")

    def _old_recorder_files(self):
        """Returns the paths of recorder output files in ``params.data_path``, sorted by label and name.

        The file names follow the labels set in ``_create_recording_devices()``. The same
        pattern (``helpers.get_recorder_files()``) is used to read the files in the evaluation, so
        that exactly the files that would be read are removed.
        """

        return [
            self.params.data_path / name
            for label in RECORDER_LABELS
            for name in helpers.get_recorder_files(self.params.data_path, label)
        ]

    def _remove_old_recorder_files(self):
        """Removes output files of recording devices of earlier runs from ``params.data_path``.

        With ``params.overwrite_files = False``, a ``FileExistsError`` is raised instead if such
        files exist. Nothing is deleted in this case, so all MPI ranks find the same files and
        raise the error. Otherwise, the files are deleted on rank 0 only.

        In both cases, all ranks then wait at a barrier, so that none of them creates new
        recorder files (in ``nest.Prepare()``) before every rank has finished the check or the
        deletion. Without the barrier, with ``overwrite_files = False``, a slow rank could find
        the new files of a fast rank and raise the error alone.
        """

        if not self.params.overwrite_files:
            old_files = self._old_recorder_files()
            if old_files:
                names = ", ".join(path.name for path in old_files)
                raise FileExistsError(
                    f"Data directory {self.params.data_path} contains output files of recording "
                    f"devices from an earlier run: {names}. Set overwrite_files=True to delete "
                    "them, or use a different data_path."
                )
        elif nest.Rank() == 0:
            old_files = self._old_recorder_files()
            for path in old_files:
                path.unlink()
            if old_files:
                print(
                    f"Removed {len(old_files)} output files of recording devices from an earlier "
                    f"run from {self.params.data_path}:"
                )
                for path in old_files:
                    print(f"  {path.name}")

        nest.SyncProcesses()

    def _setup_nest(self):
        """Initializes the NEST kernel.

        Reset the NEST kernel and pass parameters to it.
        """

        nest.ResetKernel()

        nest.set(
            local_num_threads=self.params.local_num_threads,
            resolution=self.params.sim_resolution,
            rng_seed=self.params.rng_seed,
            overwrite_files=self.params.overwrite_files,
            print_time=self.params.print_time,
        )

        helpers.message(f"RNG seed: {nest.rng_seed}")
        helpers.message(f"Total number of virtual processes: {nest.total_num_virtual_procs}")

        self._check_nest_models()

    def _check_nest_models(self):
        """Checks that the selected neuron and synapse models are available in the installed NEST.

        Without this check, a missing model would only be reported by NEST with an "unknown
        model" error when the network is created or connected.

        Raises
        ------
        ValueError
            If ``params.neuron_model`` or ``params.synapse_model`` is not available.
        """

        if self.params.neuron_model not in nest.node_models:
            raise ValueError(
                f"Neuron model '{self.params.neuron_model}' is not available in NEST "
                f"{nest.__version__}. 'iaf_psc_exp_hpc' is not part of a NEST release before "
                "v3.12; install NEST from the main branch of "
                "https://github.com/nest/nest-simulator, or use the default "
                "`neuron_model: iaf_psc_exp`."
            )

        if self.params.synapse_model not in nest.synapse_models:
            raise ValueError(
                f"Synapse model '{self.params.synapse_model}' is not available in NEST "
                f"{nest.__version__}. Use `synapse_model: static_synapse` instead."
            )

    def _create_neuronal_populations(self):
        """Creates the neuronal populations.

        The neuronal populations are created and the parameters are assigned to them.
        The initial membrane potential of the neurons is drawn from normal distributions
        dependent on the parameter ``V0_type``.

        The first and last neuron id of each population is written to file.
        """

        helpers.message("Creating neuronal populations.")

        self.pops = []
        for i in np.arange(self.params.num_pops):
            pop_params = {
                "C_m": self.params.C_m,
                "tau_m": self.params.tau_m,
                "tau_syn_ex": self.params.tau_syn,
                "tau_syn_in": self.params.tau_syn,
                # NEST's kwarg (iaf_psc_exp and iaf_psc_exp_hpc) is fixed as `E_L`, unlike renamed field
                "E_L": self.params.V_rest,
                "V_th": self.params.V_th,
                "V_reset": self.params.V_reset,
                # NEST's kwarg (iaf_psc_exp and iaf_psc_exp_hpc) is fixed as `t_ref`, unlike renamed field
                "t_ref": self.params.tau_ref,
                "I_e": self.params.DC_amp[i],
            }

            if self.params.V0_type == "optimized":
                pop_params["V_m"] = _normal(
                    mean=self.params.V0_mean_optimized[i],
                    std=self.params.V0_std_optimized[i],
                )
            else:
                pop_params["V_m"] = _normal(
                    mean=self.params.V0_mean_original,
                    std=self.params.V0_std_original,
                )

            population = nest.Create(
                self.params.neuron_model,
                n=self.params.num_neurons[i],
                params=pop_params,
            )

            self.pops.append(population)

        if nest.Rank() != 0:
            return

        if self.params.subthreshold_populations:
            warnings.warn(
                "DC-compensated populations below rheobase (may go silent): "
                f"{self.params.subthreshold_populations}"
            )

        # write node ids to file
        with open(self.params.data_path / "population_nodeids.dat", "w+") as f:
            for pop in self.pops:
                f.write(f"{pop[0].global_id} {pop[-1].global_id}\n")

    def _create_recording_devices(self):
        """Creates one recording device of each kind per population.

        Only devices which are given in ``params.rec_dev`` are created.
        """

        if len(self.params.rec_dev) == 0:
            return

        helpers.message("Creating recording devices.")

        if "spike_recorder" in self.params.rec_dev:
            helpers.message("  Creating spike recorders.")
            sd_params = {
                "record_to": "ascii",
                "label": str(self.params.data_path / "spike_recorder"),
            }
            self.spike_recorders = nest.Create(
                "spike_recorder", n=self.params.num_pops, params=sd_params
            )

        if "voltmeter" in self.params.rec_dev:
            helpers.message("  Creating voltmeters.")
            vm_params = {
                "interval": self.params.rec_V_int,
                "record_to": "ascii",
                "record_from": ["V_m"],
                "label": str(self.params.data_path / "voltmeter"),
            }
            self.voltmeters = nest.Create("voltmeter", n=self.params.num_pops, params=vm_params)

    def _create_poisson_bg_input(self):
        """Creates the Poisson generators for ongoing background input.

        Does nothing unless ``params.CC_type`` is ``"poisson"``. If ``CC_type`` is ``"dc"`` instead,
        DC input is applied for compensation in ``_create_neuronal_populations()``.
        """

        if self.params.CC_type != "poisson":
            return

        helpers.message("Creating Poisson generators for background input.")

        self.poisson_bg_input = nest.Create(
            "poisson_generator",
            n=self.params.num_pops,
            params={"rate": (np.array(self.params.K_CC) * self.params.rate_CC).tolist()},
        )

    def _create_thalamic_stim_input(self):
        """Creates the thalamic neuronal population if specified in ``params``.

        Each neuron of the thalamic population is supposed to transmit the same Poisson spike train
        to all of its targets in the cortical neuronal population, and spike trains elicited by
        different thalamic neurons should be statistically independent. In NEST, this is achieved
        with a single Poisson generator connected to all thalamic neurons which are of type
        ``parrot_neuron``; Poisson generators send independent spike trains to each of their targets
        and parrot neurons just repeat incoming spikes.

        Note that the number of thalamic neurons is not scaled with ``N_scaling``.
        """

        if not self.params.thalamic_input:
            return

        helpers.message("Creating thalamic input for external stimulation.")

        self.thalamic_population = nest.Create("parrot_neuron", n=self.params.num_th_neurons)

        self.poisson_th = nest.Create(
            "poisson_generator",
            n=1,
            params={
                "rate": self.params.th_rate,
                "start": self.params.th_start,
                "stop": self.params.th_start + self.params.th_duration,
            },
        )

    def _create_dc_stim_input(self):
        """Creates DC generators for external stimulation if specified in ``params``.

        The final amplitude is ``params.dc_transient_amp * params.K_CC_full``.
        """

        if not self.params.dc_transient:
            return

        dc_amp_stim = self.params.dc_transient_amp_populations

        helpers.message("Creating DC generators for external stimulation.")

        dc_params = {
            "amplitude": dc_amp_stim,
            "start": self.params.dc_transient_start,
            "stop": self.params.dc_transient_start + self.params.dc_transient_dur,
        }
        self.dc_stim_input = nest.Create("dc_generator", n=self.params.num_pops, params=dc_params)

    def _connect_neuronal_populations(self):
        """Creates the recurrent connections between neuronal populations."""

        helpers.message("Connecting neuronal populations recurrently.")

        delay_matrix_mean = self.params.delay_matrix_mean
        num_synapses = self.params.num_synapses
        PSC_matrix_mean = self.params.PSC_matrix_mean

        for i, target_pop in enumerate(self.pops):
            for j, source_pop in enumerate(self.pops):
                delay = nest.math.redraw(
                    _delay_distribution(
                        self.params.delay_distribution,
                        mean=delay_matrix_mean[i][j],
                        cv=self.params.delay_cv,
                    ),
                    # resulting minimum delay is equal to resolution, see:
                    # https://nest-simulator.readthedocs.io/en/latest/nest_behavior
                    # /random_numbers.html#rounding-effects-when-randomizing-delays
                    min=nest.resolution - 0.5 * nest.resolution,
                    max=np.inf,
                )

                if num_synapses[i][j] >= 0.0:
                    conn_dict_rec = {
                        "rule": "fixed_total_number",
                        "N": num_synapses[i][j],
                    }

                    if PSC_matrix_mean[i][j] < 0:
                        w_min = -np.inf
                        w_max = 0.0
                    else:
                        w_min = 0.0
                        w_max = np.inf

                    syn_dict = {
                        "synapse_model": self.params.synapse_model,
                        "weight": nest.math.redraw(
                            _normal(
                                mean=PSC_matrix_mean[i][j],
                                std=abs(PSC_matrix_mean[i][j] * self.params.weight_cv),
                            ),
                            min=w_min,
                            max=w_max,
                        ),
                        "delay": delay,
                    }
                    nest.Connect(
                        source_pop,
                        target_pop,
                        conn_spec=conn_dict_rec,
                        syn_spec=syn_dict,
                    )

    def _connect_recording_devices(self):
        """Connects the recording devices to the microcircuit."""

        if len(self.params.rec_dev) == 0:
            return

        helpers.message("Connecting recording devices.")

        for i, target_pop in enumerate(self.pops):
            if "spike_recorder" in self.params.rec_dev:
                nest.Connect(target_pop, self.spike_recorders[i])
            if "voltmeter" in self.params.rec_dev:
                nest.Connect(self.voltmeters[i], target_pop)

    def _connect_poisson_bg_input(self):
        """Connects the Poisson generators to the microcircuit."""

        if self.params.CC_type != "poisson":
            return

        helpers.message("Connecting Poisson generators for background input.")

        for i, target_pop in enumerate(self.pops):
            conn_dict_poisson = {"rule": "all_to_all"}

            syn_dict_poisson = {
                "synapse_model": self.params.synapse_model,
                "weight": self.params.PSC_ext,
                "delay": self.params.delay_CC,
            }

            nest.Connect(
                self.poisson_bg_input[i],
                target_pop,
                conn_spec=conn_dict_poisson,
                syn_spec=syn_dict_poisson,
            )

    def _connect_thalamic_stim_input(self):
        """Connects the thalamic input to the neuronal populations."""

        if not self.params.thalamic_input:
            return

        helpers.message("Connecting thalamic input.")

        # connect Poisson input to thalamic population
        nest.Connect(self.poisson_th, self.thalamic_population)

        # connect thalamic population to neuronal populations
        for i, target_pop in enumerate(self.pops):
            conn_dict_th = {
                "rule": "fixed_total_number",
                "N": self.params.num_th_synapses[i],
            }

            syn_dict_th = {
                "synapse_model": self.params.synapse_model,
                "weight": nest.math.redraw(
                    _normal(
                        mean=self.params.weight_th,
                        std=self.params.weight_th * self.params.weight_cv,
                    ),
                    min=0.0,
                    max=np.inf,
                ),
                "delay": nest.math.redraw(
                    _normal(
                        mean=self.params.delay_th_mean,
                        std=self.params.delay_th_mean * self.params.delay_th_cv,
                    ),
                    # resulting minimum delay is equal to resolution, see:
                    # https://nest-simulator.readthedocs.io/en/latest/nest_behavior
                    # /random_numbers.html#rounding-effects-when-randomizing-delays
                    min=nest.resolution - 0.5 * nest.resolution,
                    max=np.inf,
                ),
            }

            nest.Connect(
                self.thalamic_population,
                target_pop,
                conn_spec=conn_dict_th,
                syn_spec=syn_dict_th,
            )

    def _connect_dc_stim_input(self):
        """Connects the DC generators to the neuronal populations."""

        if not self.params.dc_transient:
            return

        helpers.message("Connecting DC generators.")

        for i, target_pop in enumerate(self.pops):
            nest.Connect(self.dc_stim_input[i], target_pop)
