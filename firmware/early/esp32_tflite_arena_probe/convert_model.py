"""
Converts mlp_bump_int8.tflite (downloaded from your Kaggle notebook's
saved_models.zip) into a C header the ESP32-S3 firmware can compile in
directly. Pure Python — no xxd, no WSL needed on Windows.

Usage:
    python convert_model.py mlp_bump_int8.tflite model_data.h
"""
import sys


def convert(tflite_path: str, header_path: str, array_name: str = "g_model_data"):
    with open(tflite_path, "rb") as f:
        data = f.read()

    with open(header_path, "w") as f:
        f.write("// Auto-generated from {} — do not edit by hand.\n".format(tflite_path))
        f.write("#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n")
        f.write("#include <cstdint>\n\n")
        f.write(f"alignas(16) const unsigned char {array_name}[] = {{\n")
        for i in range(0, len(data), 12):
            chunk = data[i:i + 12]
            line = ", ".join(f"0x{b:02x}" for b in chunk)
            f.write(f"  {line},\n")
        f.write("};\n\n")
        f.write(f"const unsigned int {array_name}_len = {len(data)};\n\n")
        f.write("#endif  // MODEL_DATA_H\n")

    print(f"Wrote {header_path}: {len(data):,} bytes as '{array_name}' "
          f"(and '{array_name}_len').")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert_model.py <model.tflite> <model_data.h>")
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
