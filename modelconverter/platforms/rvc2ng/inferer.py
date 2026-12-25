"""Run native RVC2NG models in the compiler emulator."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import numpy.typing as npt
from typing_extensions import override

from modelconverter.platforms.base_inferer import Inferer
from modelconverter.utils import read_image, subprocess_run
from modelconverter.utils.metadata import get_metadata


class RVC2NGInferer(Inferer):
    """Run an RVC2NG binary locally with the ``a3000conv`` emulator.

    Pass the native ``.bin`` to ``from_config()``. The emulator needs
    neither a connected device nor a separate metadata file.
    """

    @override
    def setup(self) -> None:
        """Read tensor shapes, types and order from the compiled binary.

        The emulator addresses tensors by index. The stage configuration
        still determines image layout, color encoding and resizing.
        """
        metadata = get_metadata(self.model_path)
        self.in_shapes = metadata.input_shapes
        self.in_dtypes = metadata.input_dtypes
        self.out_shapes = metadata.output_shapes
        self.out_dtypes = metadata.output_dtypes

    @override
    def infer(
        self, inputs: dict[str, Path]
    ) -> dict[str, npt.NDArray[np.generic]]:
        """Emulate one sample using one file per model input.

        Args:
            inputs: Image, ``.npy`` or ``.raw`` paths keyed by input name.
                Raw buffers must use the compiled input data type.

        Returns:
            NumPy arrays keyed by output name, with the shapes and data
            types reported by the compiler.

        """
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            model = work / "model.bin"
            model.symlink_to(self.model_path.resolve())
            sources = []
            for index, (name, shape) in enumerate(self.in_shapes.items()):
                dtype = self.in_dtypes[name]
                image = read_image(
                    inputs[name],
                    shape,
                    self.encoding[name],
                    self.resize_method[name],
                    data_type=dtype,
                    layout=self.layout[name],
                    transpose=self.layout[name] not in {"NHWC", "HWC"},
                )
                path = work / f"{index}.npy"
                np.save(
                    path,
                    image.reshape(shape).astype(
                        dtype.as_numpy_dtype(), copy=False
                    ),
                )
                sources.append(str(path))
            subprocess_run(
                [
                    "a3000conv",
                    "--opmode",
                    "emulation",
                    "--model-input",
                    str(model),
                    "--source-file",
                    " ".join(sources),
                    "--output-dir",
                    str(work),
                ]
            )
            outputs = {}
            for index, (name, shape) in enumerate(self.out_shapes.items()):
                (dump,) = work.glob(f"output_{index}_*_inferencer.bin")
                dtype = self.out_dtypes[name].as_numpy_dtype()
                outputs[name] = np.fromfile(dump, dtype).reshape(shape)
            return outputs
