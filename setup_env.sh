
[ ! -d venv ] && python3 -m venv venv

. venv/bin/activate

(
	cd 3rdparty/tosa-converter-for-tflite
	if [ ! -e ../../tosa_converter_for_tflite-*.whl ]
	then
		pip wheel .
		mv tosa_converter_for_tflite-*.whl ../..
	fi
	pip install ../../tosa_converter_for_tflite-*.whl
)

PATH="$PWD/build_compiler/tools:$PATH"
