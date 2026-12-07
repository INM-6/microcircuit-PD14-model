# -*- coding: utf-8 -*-
#
# microcircuit_example.py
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

"""
Microcircuit example (Potjans & Diesmann 2014)
----------------------------------------------

Minimal example illustrating usage of the `microcircuit` python package.
It mirrors the notebook `microcircuit_example.ipynb`.
"""

import numpy as np

import microcircuit.helpers as helpers
from microcircuit.model import Model
from microcircuit.parameter_definitions import Parameters

# Step 2: configure the network and the simulation environment.
params = Parameters()

# Reduce the network size. N_scaling and K_scaling scale the total number of
# neurons and synapses, respectively.
scaling_factor = 0.2
params.N_scaling = scaling_factor
params.K_scaling = scaling_factor

# Simulation time (ms), data path, and no progress printing.
params.t_presim = 0
params.t_sim = 200
params.data_path = "data/"
params.print_time = False

# Step 3: create the network. The UserWarnings inform that, at this scaling,
# L23E and L23I receive too little cortico-cortical input to fire in isolation.
model = Model(params)
model.create_nodes()
model.connect()

# Step 4: run the simulation.
model.simulate(params.t_presim)
model.simulate(params.t_sim)

# Step 5: plot the recorded spiking activity.
observation_interval = np.array([params.t_presim, params.t_presim + params.t_sim])
helpers.plot_raster(
    params.data_path,
    "spike_recorder",
    observation_interval[0],
    observation_interval[1],
    params.N_scaling,
)
