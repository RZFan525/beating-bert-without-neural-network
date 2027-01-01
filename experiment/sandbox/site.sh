# What depends on your machine. Read by the other scripts here; set any of these in the environment to override it.
SANDBOX=${SANDBOX:?set by the script that reads this file}
ROOT=${ROOT:-$PWD}                             # everything below is made in this folder
DATA=${DATA:-$ROOT/data/public}                # what a session sees read-only. Never the folder above it, which holds the tests
IMAGE=${IMAGE:-$ROOT/agent.sif}                # apptainer build agent.sif agent.def
AGENT=${AGENT:-$HOME/.local/bin/claude}        # the coding agent, one executable file
MODEL=${MODEL:-claude-opus-5-6}
EFFORT=${EFFORT:-max}
SCRATCH_DIR=${SCRATCH_DIR:-/tmp}               # a disk of the compute node itself
