## Installs the R packages used by networks/01_networks.R.
## Thesis environment: R 4.5.3, huge 1.6.
##   Rscript install_R_packages.R
pkgs <- c("readxl", "huge", "igraph")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
for (p in pkgs) cat(sprintf("%-8s %s\n", p, as.character(packageVersion(p))))
cat("R", R.version$major, ".", R.version$minor, "\n", sep = "")
