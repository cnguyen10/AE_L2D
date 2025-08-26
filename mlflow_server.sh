#!bin/bash
apptainer exec -B /sda2:/sda2 --no-home jax.sif mlflow server --backend-store-uri sqlite:///ea_l2d.db --port 5000
