"""Compare one ncnn float dump with the original ONNX model on identical RGB bytes."""
import sys
import numpy as np
import onnxruntime as ort

if len(sys.argv) != 3:
    sys.exit("Usage: python3 tests/check_detector.py frame.rgb output.f32")

rgb = np.fromfile(sys.argv[1], dtype=np.uint8).reshape(480, 640, 3)
bgr = np.full((320, 320, 3), 114, dtype=np.float32)
bgr[40:280] = rgb[1::2, 1::2, ::-1]
bgr -= [103.53, 116.28, 123.675]
bgr *= [0.017429, 0.017507, 0.017125]
image = bgr.transpose(2, 0, 1)[None]
model = ort.InferenceSession("models/nanodet-plus-m_320.onnx", providers=["CPUExecutionProvider"])
expected = model.run(None, {model.get_inputs()[0].name: image})[0]
actual = np.fromfile(sys.argv[2], dtype=np.float32).reshape(1, 2125, 112)
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False)
print("Maximum absolute error", np.max(np.abs(actual - expected)))
