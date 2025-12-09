#!/bin/bash

# Array of file numbers

# jbsub -queue x86_24h \
#         -proj 5114 \
#         -name MPI_sampler_reac \
#         -mem 950G \
#         -c 64 \
#         -out MPI_sampler_reac.log \
#         -err MPI_sampler_reac.log \
#         mpirun_openmpi -np 64 python MPI_sampler_reac.py

# jbsub -queue x86_24h \
#         -proj 5114 \
#         -name MPI_sampler_prod \
#         -mem 950G \
#         -c 64 \
#         -out MPI_sampler_prod.log \
#         -err MPI_sampler_prod.log \
#         mpirun_openmpi -np 64 python MPI_sampler_prod.py

jbsub -queue x86_6h \
        -proj 5114 \
        -name ffsim_sampler_reac \
        -mem 400G \
        -c 32 \
        -out ffsim_sampler_reac.log \
        -err ffsim_sampler_reac.log \
        python ffsim_sampler_reac.py

# jbsub -queue x86_24h \
#         -proj 5114 \
#         -name ffsim_sampler_prod \
#         -mem 200G \
#         -c 8+4 \
#         -out ffsim_sampler_prod.log \
#         -err ffsim_sampler_prod.log \
#         -require "a100_80gb"\
#         python ffsim_sampler_prod.py
