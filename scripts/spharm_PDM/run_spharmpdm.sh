#!/bin/bash

# Run the SPHARM-PDM pipeline for a given subject and hemisphere.
: "${INPUT_DIR:?Set INPUT_DIR to the input mesh directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the output directory}"
: "${SLICER_SALT_BIN:?Set SLICER_SALT_BIN to the SlicerSALT executable}"

export VOXEL_SPACING=0.1
      # Finer resolution (was 0.5)
export PADDING_SIZE=5         # Adequate padding
"$SLICER_SALT_BIN" --no-main-window --python-script scripts/spharmpdm_shape_descriptors.py
