# before using you need to install BLAS and CBLAS, e.g. on Ubuntu 24<
 ```bash
 sudo apt install libatlas-base-dev
 ```
this will not work on ubutu 25 you need to install OpenBLAS instead
```bash
sudo apt install libopenblas-dev
```
sometimes conda will overwrite the links to the BLAS libraries, if you have conda installed and you get an error about missing BLAS symbols,
```bash
conda install -c conda-forge "blas=*=openblas" openblas
```
# bsa.geoconv — BLAS-backed components

Prerequisites (Ubuntu)
```bash
sudo apt update
sudo apt install libatlas-base-dev
```

then you need to compile the setup inplace
```bash
python setup.py build_ext --inplace
```

Notes
- Ensure a BLAS/CBLAS implementation is present (e.g., libatlas, OpenBLAS).
- If you see linking errors, verify that the include and library paths are accessible to your compiler.
