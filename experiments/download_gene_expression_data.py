# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Code adapted from https://github.com/Jinzhou-Li/RootCauseDiscovery

import julia

julia.install()
from julia import Main

import pandas as pd

Main.eval(
    """
    import Pkg
    Pkg.add("CSV")
    Pkg.add(Pkg.PackageSpec(url="https://github.com/biona001/RootCauseDiscovery.git", subdir="julia"))

    using RootCauseDiscovery
    using CSV

    gc_int, gc_obs, truth = RootCauseDiscovery.QC_gene_expression_data()

    outdir = "data/gene_data/"
    isdir(outdir) || mkpath(outdir)

    CSV.write(joinpath(outdir, "gc_int.csv"), gc_int)
    CSV.write(joinpath(outdir, "gc_obs.csv"), gc_obs)
    CSV.write(joinpath(outdir, "truth.csv"), truth)                        
    """
)

outdir = "data/gene_data/"
# Transpose the data so that rows are samples and columns are genes
gc_int, gc_obs = pd.read_csv(f"{outdir}/gc_int.csv", index_col=0), pd.read_csv(f"{outdir}/gc_obs.csv", index_col=0)
gc_int.T.to_csv(f"{outdir}/gc_int.csv")
gc_obs.T.to_csv(f"{outdir}/gc_obs.csv")
