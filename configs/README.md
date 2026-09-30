# Experiment configurations

`config.ini` is the default configuration used by `run.py`. The remaining
top-level files are small dataset or model examples.

Subdirectories preserve the source experiment group names so historical runs
can still be identified. Files under `legacy/` use an older schema and are kept
only as references; they are not accepted by the current training pipeline.

All machine-specific paths were replaced with neutral placeholders under
`/path/to`. Copy a configuration, point it at locally available data, and write
outputs beneath `/path/to/logs` or another ignored directory.

Do not add credentials, usernames, mount points, scheduler directives, or
absolute paths to checked-in configurations.
