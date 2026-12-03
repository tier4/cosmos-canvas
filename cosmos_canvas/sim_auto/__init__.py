# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3-Nano-Sim-Auto as a carla_canvas backend (``renderer.backend: cosmos_canvas.sim_auto:Cosmos3Renderer``).

The renderer imports carla_canvas; ``cosmos_canvas.sim_auto.stream`` (the model alone) does not.
"""

__all__ = ["Cosmos3Renderer"]


def __getattr__(name: str):
    if name == "Cosmos3Renderer":
        from .renderer import Cosmos3Renderer

        return Cosmos3Renderer
    raise AttributeError(name)
