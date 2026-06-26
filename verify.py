import os
import glob
import ctypes

print("=" * 60)
print("1) ONNX Runtime")
print("=" * 60)
import onnxruntime as ort
print("versión:", ort.__version__)
print("providers disponibles:", ort.get_available_providers())
print("device:", ort.get_device())  # 'GPU' si el build es gpu

# ¿Es el paquete CPU o el GPU?
import importlib.metadata as md
pkgs = {d.metadata["Name"].lower() for d in md.distributions()}
print("onnxruntime instalado:", "onnxruntime" in pkgs)
print("onnxruntime-gpu instalado:", "onnxruntime-gpu" in pkgs)

print("\n" + "=" * 60)
print("2) Torch / CUDA / cuDNN (si torch está presente)")
print("=" * 60)
try:
    import torch
    print("torch:", torch.__version__)
    print("torch CUDA disponible:", torch.cuda.is_available())
    print("torch CUDA build:", torch.version.cuda)
    print("torch cuDNN:", torch.backends.cudnn.version())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch no disponible:", e)

print("\n" + "=" * 60)
print("3) Librerías CUDA/cuDNN visibles en el filesystem")
print("=" * 60)
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH", "(vacío)"))
import site
search_dirs = site.getsitepackages() + [os.path.expanduser("~/.local/lib")]
for pattern in ["**/libcudnn.so*", "**/libcublas.so*", "**/libcudart.so*"]:
    found = []
    for d in search_dirs:
        found += glob.glob(os.path.join(d, pattern), recursive=True)
    print(f"{pattern}: {found[:3] if found else 'NO ENCONTRADO'}")

print("\n" + "=" * 60)
print("4) ¿Se puede CARGAR cuDNN? (intento directo)")
print("=" * 60)
for lib in ["libcudnn.so.9", "libcublas.so.12", "libcudart.so.12"]:
    try:
        ctypes.CDLL(lib)
        print(f"OK  -> {lib}")
    except OSError as e:
        print(f"FALLA -> {lib}: {e}")

print("\n" + "=" * 60)
print("5) Sesión REAL forzando CUDA (verbose = imprime el motivo)")
print("=" * 60)
ort.set_default_logger_severity(0)  # 0 = VERBOSE: dice por qué falla CUDA
try:
    import numpy as np
    from onnx import helper, TensorProto
    # modelo trivial: Identity, sin necesitar archivo externo
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph([node], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

    sess = ort.InferenceSession(
        model.SerializeToString(),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    print(">> providers activos en la sesión:", sess.get_providers())
    out = sess.run(None, {"x": np.eye(2, dtype=np.float32)})
    print(">> inferencia OK, salida:\n", out[0])
    if "CUDAExecutionProvider" in sess.get_providers():
        print("\n✅ CUDA ACTIVO")
    else:
        print("\n⚠️  Cayó a CPU — revisa el log verboso de arriba (libcudnn/libcublas)")
except Exception as e:
    print("ERROR creando la sesión:", repr(e))
finally:
    ort.set_default_logger_severity(2)  # vuelve a WARNING