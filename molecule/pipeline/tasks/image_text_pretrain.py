"""
Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see licenses/LICENSE_Lavis.md or https://opensource.org/licenses/BSD-3-Clause
"""

from pipeline.common.registry import registry
from pipeline.tasks.base_task import BaseTask


@registry.register_task("image_text_pretrain")
class ImageTextPretrainTask(BaseTask):
    def __init__(self):
        super().__init__()
