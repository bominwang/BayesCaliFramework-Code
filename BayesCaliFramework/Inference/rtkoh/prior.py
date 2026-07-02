# -*- coding: utf-8 -*-
"""Prior adapter for finite-mixture RTKOH."""
from __future__ import annotations

import torch

from BayesCaliFramework.Discrepancy.rtkoh_discrepancy import RTKOHDiscrepancy

Tensor = torch.Tensor


class RTKOHBasePrior:
    """Theta prior adapter used by TMCMC for finite-mixture RTKOH."""

    def __init__(self, model: RTKOHDiscrepancy) -> None:
        self.model = model

    def log_pdf(self, z: Tensor) -> Tensor:
        return self.model.log_base_prior(z)
