# 01_networks.R - data preparation, networks and toxic units (thesis Sections 2.1, 2.2, 2.5).
#
# Run from this folder:  Rscript 01_networks.R           all units, seeds 42 and 1-9
#                        Rscript 01_networks.R --quick   seed 42 only
# Then run 01b_partitions_leiden.py and 02_analyses.py, which read outputs/R/.
#
# Units: MAIN = the 5 basins, CROSS = 8 sections + Tajo + Basque Country (10 units without
# shared sites). Networks are fitted for all 13 units. A StARS fit takes 1-2 min, the full
# run 3-4 h; finished fits are cached, so the script can be restarted.

suppressPackageStartupMessages({ library(readxl); library(huge); library(igraph) })

# -------------------------
# 0. Paths and parameters
# -------------------------
ROOT <- local({
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grep("^--file=", a)])
  if (length(f)) dirname(normalizePath(f)) else getwd()
})
IN   <- file.path(ROOT, "inputs")
OUT  <- file.path(ROOT, "outputs", "R")
for (d in c("networks", "networks_adjusted", "partitions", "partitions_fastgreedy", "unit_data", "cache"))
  dir.create(file.path(OUT, d), recursive = TRUE, showWarnings = FALSE)
QUICK <- "--quick" %in% commandArgs(TRUE)

PANGAEA   <- file.path(IN, "Finckh_Carmona_2023_PANGAEA_R1.xlsx")
MDL_FILE  <- file.path(IN, "MDL_CECs_summary.csv")
TRIDENT   <- file.path(IN, "TRIDENT_prediction_results_EC10_GRO.csv")
TRID_MAP  <- file.path(IN, "Danube_TRIDENT_mapping.csv")

PREV_THRESH     <- 0.10   # detected at >= 10 % of the basin sites
MIN_DETECT_UNIT <- 2L     # >= 2 detections inside a unit
DEFAULT_PSEUDO  <- 1      # ng/L floor where no MDL is known
BASIN_MIN_N     <- 20     # minimum sites for a unit
SECTION_MIN_N   <- 30     # -> Rhine 2 sections, Danube and Elbe 3
STARS_REPNUM    <- 100    # StARS subsamples
STARS_THRESH    <- 0.05   # StARS instability threshold (beta)
NLAMBDA         <- 30
MAIN_SEED       <- 42
NETWORK_SEEDS   <- if (QUICK) MAIN_SEED else c(42, 1:9)
.sa <- sub("^--seeds=", "", grep("^--seeds=", commandArgs(TRUE), value = TRUE))
if (length(.sa)) NETWORK_SEEDS <- as.integer(strsplit(.sa, ",")[[1]])
TUC_DROP          <- c("DEET", "Methocarbamol")   # implausible TRIDENT EC10-GRO predictions
TUC_EC10_OVERRIDE <- c(Caffeine = 1e7)            # ng/L (10 mg/L)

# -------------------------
# 1. Data (2.1)
# -------------------------
b_raw <- read_excel(PANGAEA, sheet = "B_parameters_info", col_names = FALSE, .name_repair = "minimal")
hdr   <- which(b_raw[[1]] == "Sample code")
sites_meta <- as.data.frame(b_raw[(hdr + 1):nrow(b_raw), ])
colnames(sites_meta) <- as.character(unlist(b_raw[hdr, ]))
sites_meta$site_id     <- sites_meta[["Sample code"]]
sites_meta$lat         <- suppressWarnings(as.numeric(sites_meta[["Latitude"]]))
sites_meta$lon         <- suppressWarnings(as.numeric(sites_meta[["Longitude"]]))
sites_meta$river_basin <- sites_meta[["River basin"]]
sites_meta$country     <- sites_meta[["Country"]]

ab <- read_excel(PANGAEA, sheet = "A_B_results", col_names = FALSE, .name_repair = "minimal")
name_row  <- which(ab[[1]] == "Name")
first_eus <- which(grepl("^EUS_", as.character(unlist(ab[name_row, ]))))[1]
data_rows <- (name_row + 1):nrow(ab)
compounds <- as.character(ab[[1]][data_rows])
inchikey  <- as.character(ab[[6]][data_rows])
conc_mat  <- apply(ab[data_rows, first_eus:ncol(ab)], 2, function(z) suppressWarnings(as.numeric(z)))
rownames(conc_mat) <- compounds
colnames(conc_mat) <- as.character(unlist(ab[name_row, first_eus:ncol(ab)]))
conc_mat[is.na(conc_mat)] <- 0

# MDL/2 per compound (InChIKey first, then name), 1 ng/L where unmatched
mdl_tab <- read.csv(MDL_FILE, stringsAsFactors = FALSE)
mdl_by_ik   <- setNames(mdl_tab$mdl_value_ng_L, toupper(trimws(mdl_tab$inchikey)))
mdl_by_name <- setNames(mdl_tab$mdl_value_ng_L, tolower(trimws(mdl_tab$chemical_name)))
mdl_ngL <- setNames(mdl_by_ik[toupper(trimws(inchikey))], compounds)
um <- is.na(mdl_ngL); mdl_ngL[um] <- mdl_by_name[tolower(trimws(compounds))[um]]
um <- is.na(mdl_ngL)
mdl_half_ngL <- mdl_ngL / 2; mdl_half_ngL[um] <- DEFAULT_PSEUDO
message(sprintf("[data] %d sites, %d compounds; MDL matched for %d", ncol(conc_mat), nrow(conc_mat), sum(!um)))

# -------------------------
# 2. Spatial units (2.1)
# -------------------------
basin_counts <- sort(table(sites_meta$river_basin), decreasing = TRUE)
big_basins   <- names(basin_counts)[basin_counts >= BASIN_MIN_N]
safe_name    <- function(x) gsub("[^A-Za-z0-9]+", "_", x)
basin_units  <- lapply(big_basins, function(bn)
  list(safe = paste0("Basin_", safe_name(bn)), label = bn, level = "basin", basin = bn,
       site_ids = sites_meta$site_id[sites_meta$river_basin %in% bn]))

SECTION_SPEC <- list(Elbe = "lat", Rhine = "lat", Danube = "lon")   # upstream = low value
make_sections <- function(bn, ax) {
  sm <- sites_meta[sites_meta$river_basin %in% bn & is.finite(sites_meta[[ax]]), ]
  k  <- min(3L, as.integer(floor(nrow(sm) / SECTION_MIN_N)))
  if (k < 2L) return(list())
  qs   <- quantile(sm[[ax]], seq_len(k - 1L) / k)
  tile <- as.integer(cut(sm[[ax]], breaks = c(-Inf, qs, Inf)))
  pos  <- if (k == 2L) c("Upper", "Lower") else c("Upper", "Middle", "Lower")
  lapply(seq_len(k), function(i)
    list(safe = paste0("Sec_", safe_name(bn), "_", pos[i]), label = paste(pos[i], bn, "section"),
         level = "section", basin = bn, site_ids = sm$site_id[tile == i]))
}
section_units <- unlist(lapply(intersect(names(SECTION_SPEC), big_basins),
                               function(bn) make_sections(bn, SECTION_SPEC[[bn]])), recursive = FALSE)
section_units <- Filter(function(u) length(u$site_ids) >= BASIN_MIN_N, section_units)

ALL_UNITS <- c(basin_units, section_units)
names(ALL_UNITS) <- vapply(ALL_UNITS, `[[`, "", "safe")
# optional subset for testing: --units=Basin_Tajo,Sec_Rhine_Upper
.ua <- sub("^--units=", "", grep("^--units=", commandArgs(TRUE), value = TRUE))
ONLY <- if (length(.ua)) strsplit(.ua, ",")[[1]] else NULL
split_basins <- unique(vapply(section_units, `[[`, "", "basin"))
MAIN  <- vapply(basin_units, `[[`, "", "safe")
CROSS <- c(vapply(section_units, `[[`, "", "safe"),
           vapply(Filter(function(u) !(u$basin %in% split_basins), basin_units), `[[`, "", "safe"))
units_tab <- do.call(rbind, lapply(ALL_UNITS, function(u) data.frame(
  unit = u$safe, label = u$label, level = u$level, basin = u$basin,
  n_sites = length(intersect(u$site_ids, colnames(conc_mat))),
  in_main = u$safe %in% MAIN, in_cross = u$safe %in% CROSS)))
write.csv(units_tab, file.path(OUT, "units.csv"), row.names = FALSE)
write.csv(do.call(rbind, lapply(ALL_UNITS, function(u) data.frame(unit = u$safe, site_id = u$site_ids))),
          file.path(OUT, "unit_sites.csv"), row.names = FALSE)
# the CROSS units must not share a site
cs <- unlist(lapply(ALL_UNITS[CROSS], `[[`, "site_ids")); stopifnot(!anyDuplicated(cs))
message("[units] MAIN: ", paste(MAIN, collapse = ", "))
message("[units] CROSS (", length(CROSS), ", non-overlapping): ", paste(CROSS, collapse = ", "))
if (!is.null(ONLY)) { ALL_UNITS <- ALL_UNITS[intersect(names(ALL_UNITS), ONLY)]; message("[units] test subset: ", paste(names(ALL_UNITS), collapse = ", ")) }

# site table for Python (coordinates, covariates, position along the river)
axis_of <- c(Danube = "lon", Elbe = "lat", Rhine = "lat", Tajo = "lon")
# 81 sites have only a year as sampling date: year and month are set to NA
sd_raw    <- trimws(sites_meta[["Sampling date"]])
samp_date <- as.Date(ifelse(grepl("^\\d{4}-\\d{2}-\\d{2}", sd_raw), substr(sd_raw, 1, 10), NA))
sites_tab <- data.frame(
  site_id = sites_meta$site_id, river_basin = sites_meta$river_basin, country = sites_meta$country,
  lat = sites_meta$lat, lon = sites_meta$lon,
  udf = suppressWarnings(as.numeric(sites_meta[["Urban discharge fraction (UDF)"]])),
  stream_order = suppressWarnings(as.numeric(sites_meta[["Stream order by Strahler"]])),
  year = as.integer(format(samp_date, "%Y")), month = as.integer(format(samp_date, "%m")))
sites_tab$position <- ifelse(sites_tab$river_basin %in% names(axis_of) &
                               axis_of[sites_tab$river_basin] %in% "lon", sites_tab$lon, sites_tab$lat)
write.csv(sites_tab, file.path(OUT, "sites.csv"), row.names = FALSE)

# -------------------------
# 3. Node set and unit matrices (2.1)
# -------------------------
REF_SITES <- intersect(sites_meta$site_id[sites_meta$river_basin %in% big_basins], colnames(conc_mat))
ref_sub   <- conc_mat[, REF_SITES, drop = FALSE]
KEEP_GLOBAL <- rownames(ref_sub)[rowSums(ref_sub > 0) >= max(2L, ceiling(PREV_THRESH * ncol(ref_sub)))]
message(sprintf("[nodes] global node set: %d compounds detected at >= %.0f %% of %d sites",
                length(KEEP_GLOBAL), 100 * PREV_THRESH, length(REF_SITES)))
write.csv(data.frame(compound = names(mdl_half_ngL), mdl_half_ngL = unname(mdl_half_ngL),
                     in_node_set = names(mdl_half_ngL) %in% KEEP_GLOBAL),
          file.path(OUT, "compound_floor.csv"), row.names = FALSE)

prep_unit <- function(site_ids) {
  sites <- intersect(site_ids, colnames(conc_mat))
  sub   <- conc_mat[, sites, drop = FALSE]
  keep  <- rownames(sub) %in% KEEP_GLOBAL & rowSums(sub > 0) >= MIN_DETECT_UNIT
  sub   <- sub[keep, , drop = FALSE]
  fl    <- matrix(mdl_half_ngL[rownames(sub)], nrow(sub), ncol(sub))
  subf  <- sub; subf[sub == 0] <- fl[sub == 0]
  list(raw = sub, Xlog = log10(t(subf)))      # Xlog: sites x compounds
}

# -------------------------
# 4. Networks (2.2) and fast-greedy partitions
# -------------------------
fit_glasso <- function(Xlog, seed = MAIN_SEED) {
  if (!exists(".Random.seed", envir = .GlobalEnv)) runif(1)
  old <- get(".Random.seed", envir = .GlobalEnv); on.exit(assign(".Random.seed", old, envir = .GlobalEnv))
  set.seed(seed)
  h   <- huge(as.matrix(Xlog), method = "glasso", nlambda = NLAMBDA, cov.output = TRUE, verbose = FALSE)
  sel <- huge.select(h, criterion = "stars", stars.thresh = STARS_THRESH, rep.num = STARS_REPNUM, verbose = FALSE)
  Om  <- as.matrix(sel$opt.icov); d <- sqrt(diag(Om))
  pc  <- -Om / outer(d, d); diag(pc) <- 0
  A   <- pc * (as.matrix(sel$refit) != 0); dimnames(A) <- list(colnames(Xlog), colnames(Xlog))
  A   <- (A + t(A)) / 2
  W   <- abs(A); W <- pmax(W, t(W)); diag(W) <- 0          # weight = |partial correlation|
  lam <- sel$opt.lambda; rm(h, sel); invisible(gc())      # free memory (~2.5 GB per fit)
  list(W = W, lambda = lam, n_neg = sum(A[upper.tri(A)] < 0))
}
cached_fit <- function(key, Xlog, seed) {
  f <- file.path(OUT, "cache", paste0(key, ".rds"))
  if (file.exists(f)) return(readRDS(f))
  t0 <- Sys.time(); r <- fit_glasso(Xlog, seed); saveRDS(r, f)
  message(sprintf("  [fit] %-40s lambda %.4f  edges %4d  [%.0fs]", key, r$lambda, sum(r$W[upper.tri(r$W)] > 0),
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  r
}
# fast-greedy, C1 = largest; replaced by Leiden in 01b_partitions_leiden.py
fast_greedy <- function(W) {
  g <- graph_from_adjacency_matrix(W, mode = "undirected", weighted = TRUE, diag = FALSE)
  m <- membership(cluster_fast_greedy(g, weights = E(g)$weight))
  setNames(match(m, as.integer(names(sort(table(m), decreasing = TRUE)))), V(g)$name)
}
connected <- function(W) rownames(W)[rowSums(W > 0) > 0]
ari <- function(a, b) igraph::compare(as.integer(factor(a)), as.integer(factor(b)), method = "adjusted.rand")

prep <- lapply(ALL_UNITS, function(u) prep_unit(u$site_ids))
for (u in names(prep)) {           # unit matrices for Python
  write.csv(prep[[u]]$Xlog, file.path(OUT, "unit_data", paste0(u, "__Xlog.csv")))
  write.csv(t(prep[[u]]$raw), file.path(OUT, "unit_data", paste0(u, "__raw.csv")))
}

fits <- list(); parts <- list()
for (seed in NETWORK_SEEDS) {
  message("[networks] seed ", seed)
  dir.create(file.path(OUT, "networks", paste0("seed_", seed)), showWarnings = FALSE)
  prow <- list()
  for (u in names(ALL_UNITS)) {
    r <- cached_fit(sprintf("glasso_%s_seed%d", u, seed), prep[[u]]$Xlog, seed)
    fits[[paste(u, seed)]] <- r
    write.csv(r$W, file.path(OUT, "networks", paste0("seed_", seed), paste0(u, ".csv")))
    fg <- fast_greedy(r$W)
    prow[[u]] <- data.frame(unit = u, compound = names(fg), community_R = unname(fg),
                            connected = names(fg) %in% connected(r$W))
  }
  parts[[as.character(seed)]] <- do.call(rbind, prow)
  write.csv(parts[[as.character(seed)]], file.path(OUT, "partitions", paste0("seed_", seed, ".csv")), row.names = FALSE)
  # kept for Figure S5: 01b_partitions_leiden.py overwrites partitions/
  write.csv(parts[[as.character(seed)]], file.path(OUT, "partitions_fastgreedy", paste0("seed_", seed, ".csv")), row.names = FALSE)
}
P42 <- parts[[as.character(MAIN_SEED)]]
ref_part <- function(u, P = P42) { d <- P[P$unit == u & P$connected, ]; setNames(d$community_R, d$compound) }

# one row per unit and seed
manifest <- do.call(rbind, lapply(names(fits), function(k) {
  u <- sub(" .*", "", k); s <- as.integer(sub(".* ", "", k)); W <- fits[[k]]$W
  data.frame(unit = u, seed = s, n_sites = nrow(prep[[u]]$Xlog), n_nodes = nrow(W),
             n_edges = sum(W[upper.tri(W)] > 0), n_isolates = sum(rowSums(W > 0) == 0),
             lambda = fits[[k]]$lambda, negative_edges = fits[[k]]$n_neg)
}))
write.csv(manifest, file.path(OUT, "networks_manifest.csv"), row.names = FALSE)

# -------------------------
# 5. Table 1
# -------------------------
net_summary <- do.call(rbind, lapply(names(ALL_UNITS), function(u) {
  W <- fits[[paste(u, MAIN_SEED)]]$W; cn <- connected(W)
  g <- graph_from_adjacency_matrix(W[cn, cn], mode = "undirected", weighted = TRUE, diag = FALSE)
  m <- ref_part(u)[V(g)$name]; comp <- components(g)
  data.frame(unit = u, n_sites = nrow(prep[[u]]$Xlog), compounds = nrow(W), connected = length(cn),
             share_isolated = 1 - length(cn) / nrow(W), lambda = fits[[paste(u, MAIN_SEED)]]$lambda,
             edges = ecount(g), density_connected = edge_density(g), mean_degree = mean(degree(g)),
             components = comp$no, largest_component = max(comp$csize),
             communities = length(unique(m)),
             Q_weighted = modularity(g, as.integer(factor(m)), weights = E(g)$weight))
}))
write.csv(net_summary, file.path(OUT, "table1_network_summary.csv"), row.names = FALSE)
print(net_summary[, c("unit", "compounds", "connected", "edges", "communities", "Q_weighted")], digits = 3)

# -------------------------
# 6. Partition comparisons (2.7)
# -------------------------
# network seed: lowest ARI to seed 42 over seeds 1-9
if (length(NETWORK_SEEDS) > 1) {
  seed_tab <- do.call(rbind, lapply(names(ALL_UNITS), function(u) {
    ref <- ref_part(u)
    do.call(rbind, lapply(setdiff(NETWORK_SEEDS, MAIN_SEED), function(s) {
      alt <- ref_part(u, parts[[as.character(s)]]); cm <- intersect(names(ref), names(alt))
      W <- fits[[paste(u, s)]]$W
      data.frame(unit = u, seed = s, lambda = fits[[paste(u, s)]]$lambda, edges = sum(W[upper.tri(W)] > 0),
                 ARI_vs_seed42 = ari(ref[cm], alt[cm]))
    }))
  }))
  write.csv(seed_tab, file.path(OUT, "seed_comparison.csv"), row.names = FALSE)
  seed_sum <- aggregate(cbind(ARI_min = ARI_vs_seed42, edges_min = edges) ~ unit, seed_tab, min)
  seed_sum$edges_max <- aggregate(edges ~ unit, seed_tab, max)$edges
  seed_sum$identical_to_reference <- seed_sum$ARI_min > 1 - 1e-9 &
    seed_sum$edges_min == seed_sum$edges_max &
    seed_sum$edges_min == manifest$n_edges[manifest$seed == MAIN_SEED][match(seed_sum$unit, manifest$unit[manifest$seed == MAIN_SEED])]
  write.csv(seed_sum, file.path(OUT, "seed_comparison_summary.csv"), row.names = FALSE)
  message(sprintf("[seeds] partition unchanged under seeds 1-9 in %d of %d units",
                  sum(seed_sum$identical_to_reference), nrow(seed_sum)))
}

# spatial scale: ARI between two units over the compounds connected in both;
# relation = nested (basin vs own section), same_river or different_river
uu <- names(ALL_UNITS); pr <- list()
for (i in seq_along(uu)) for (j in seq_along(uu)) if (i < j) {
  a <- ref_part(uu[i]); b <- ref_part(uu[j]); cm <- intersect(names(a), names(b))
  ra <- ALL_UNITS[[uu[i]]]$basin; rb <- ALL_UNITS[[uu[j]]]$basin
  rel <- if (ra != rb) "different_river" else if (ALL_UNITS[[uu[i]]]$level != ALL_UNITS[[uu[j]]]$level) "nested" else "same_river"
  pr[[length(pr) + 1]] <- data.frame(unit_1 = uu[i], unit_2 = uu[j], relation = rel,
                                     in_cross = uu[i] %in% CROSS && uu[j] %in% CROSS,
                                     n_common = length(cm), ARI = if (length(cm) >= 5) ari(a[cm], b[cm]) else NA)
}
pairs <- do.call(rbind, pr)
write.csv(pairs, file.path(OUT, "unit_pairs_ari.csv"), row.names = FALSE)
cp <- pairs[pairs$in_cross, ]
if (sum(cp$relation == "same_river") >= 2 && sum(cp$relation == "different_river") >= 2) {
  wt <- suppressWarnings(wilcox.test(cp$ARI[cp$relation == "same_river"], cp$ARI[cp$relation == "different_river"]))
  message(sprintf("[scale] CROSS pairs: same river median ARI %.2f (n = %d) vs different rivers %.2f (n = %d), Mann-Whitney p = %.3f",
                  median(cp$ARI[cp$relation == "same_river"]), sum(cp$relation == "same_river"),
                  median(cp$ARI[cp$relation == "different_river"]), sum(cp$relation == "different_river"), wt$p.value))
}

# -------------------------
# 7. Covariate-adjusted networks (2.10.1)
# -------------------------
# UDF, stream order and position (z-scored, missing -> median + indicator),
# year as categories, month as sin/cos
design <- function(cov) {
  cols <- list()
  for (c in c("udf", "stream_order", "position")) {
    v <- cov[[c]]; miss <- is.na(v)
    if (sum(!miss) < 3 || isTRUE(sd(v, na.rm = TRUE) == 0)) next
    vf <- v; vf[miss] <- median(v, na.rm = TRUE)
    cols[[c]] <- (vf - mean(v, na.rm = TRUE)) / (sd(v, na.rm = TRUE) + 1e-12)
    if (any(miss) && !all(miss)) cols[[paste0(c, "_missing")]] <- as.numeric(miss)
  }
  yr <- cov$year
  if (any(!is.na(yr))) {
    for (y in sort(unique(na.omit(yr)))[-1]) cols[[paste0("year_", y)]] <- as.numeric(yr %in% y)
    if (any(is.na(yr))) cols[["year_missing"]] <- as.numeric(is.na(yr))
  }
  mo <- cov$month
  if (sum(!is.na(mo)) > 3 && length(unique(na.omit(mo))) > 2) {
    mm <- mo; mm[is.na(mm)] <- median(mo, na.rm = TRUE)
    cols$month_sin <- sin(2 * pi * mm / 12); cols$month_cos <- cos(2 * pi * mm / 12)
  }
  cbind(intercept = 1, if (length(cols)) do.call(cbind, cols))
}
adj_rows <- list(); adj_parts <- list()
for (u in names(ALL_UNITS)) {
  X   <- prep[[u]]$Xlog
  cov <- sites_tab[match(rownames(X), sites_tab$site_id), ]
  Xd  <- design(cov)
  Xres <- qr.resid(qr(Xd), X)
  r <- cached_fit(sprintf("adjusted_%s_seed%d", u, MAIN_SEED), Xres, MAIN_SEED)
  write.csv(r$W, file.path(OUT, "networks_adjusted", paste0(u, ".csv")))
  fa <- fast_greedy(r$W); ca <- connected(r$W)
  ref <- ref_part(u); cm <- intersect(names(ref), ca)
  adj_parts[[u]] <- data.frame(unit = u, compound = names(fa), community_adjusted = unname(fa), connected = names(fa) %in% ca)
  adj_rows[[u]] <- data.frame(unit = u, covariate_columns = ncol(Xd) - 1,
                              median_R2_covariates = median(1 - colSums(Xres^2) / colSums(scale(X, scale = FALSE)^2)),
                              lambda = r$lambda, edges = sum(r$W[upper.tri(r$W)] > 0),
                              communities = length(unique(fa[ca])), ARI_adjusted_vs_reference = ari(ref[cm], fa[cm]))
}
write.csv(do.call(rbind, adj_parts), file.path(OUT, "partitions_adjusted.csv"), row.names = FALSE)
write.csv(do.call(rbind, adj_rows), file.path(OUT, "adjusted_partition_change.csv"), row.names = FALSE)

# -------------------------
# 8. Toxic units (2.5)
# -------------------------
pred <- read.csv(TRIDENT, check.names = FALSE); map <- read.csv(TRID_MAP, check.names = FALSE)
# compound -> SMILES -> EC10, first match
ec10_ngL <- setNames(pred[["predictions (mg/L)"]][match(map$SMILES, pred$SMILES)] * 1e6, map$cmpdname)
ec10_ngL <- ec10_ngL[!duplicated(names(ec10_ngL))]
ec10_ngL <- ec10_ngL[is.finite(ec10_ngL)]
have <- intersect(rownames(conc_mat), names(ec10_ngL))
tu_mat <- sweep(conc_mat[have, ], 1, ec10_ngL[have], "/"); tu_mat[!is.finite(tu_mat)] <- 0
tu_corr <- tu_mat[!rownames(tu_mat) %in% TUC_DROP, , drop = FALSE]
for (cmp in intersect(names(TUC_EC10_OVERRIDE), rownames(tu_corr)))
  tu_corr[cmp, ] <- conc_mat[cmp, colnames(tu_corr)] / TUC_EC10_OVERRIDE[[cmp]]
tu_share <- rowSums(tu_mat) / sum(tu_mat)
write.csv(data.frame(compound = c(TUC_DROP, names(TUC_EC10_OVERRIDE)),
                     action = c(rep("excluded", length(TUC_DROP)), "EC10 replaced"),
                     ec10_trident_ngL = unname(ec10_ngL[c(TUC_DROP, names(TUC_EC10_OVERRIDE))]),
                     ec10_used_ngL = c(rep(NA, length(TUC_DROP)), unname(TUC_EC10_OVERRIDE)),
                     share_of_total_sumTU_before = unname(tu_share[c(TUC_DROP, names(TUC_EC10_OVERRIDE))])),
          file.path(OUT, "tu_correction_log.csv"), row.names = FALSE)
site_tu <- data.frame(site_id = colnames(tu_mat), sumTU_original = colSums(tu_mat),
                      sumTU_corrected = colSums(tu_corr)[colnames(tu_mat)])
write.csv(site_tu, file.path(OUT, "sites_sumTU.csv"), row.names = FALSE)
stress_units <- do.call(rbind, lapply(ALL_UNITS, function(u) do.call(rbind, lapply(c("original", "corrected"), function(v) {
  x <- site_tu[[paste0("sumTU_", v)]][site_tu$site_id %in% u$site_ids]
  data.frame(unit = u$safe, tu_version = v, n_sites_tu = length(x), median = median(x), mean = mean(x),
             meanlog = mean(log10(x + 1e-6)), p95 = unname(quantile(x, 0.95)))
}))))
write.csv(stress_units, file.path(OUT, "stress_units.csv"), row.names = FALSE)
message(sprintf("[TU] %d compounds with EC10; DEET + methocarbamol = %.0f %% of summed sum-TU",
                nrow(tu_mat), 100 * sum(tu_share[intersect(TUC_DROP, names(tu_share))])))

# -------------------------
# 9. Run info
# -------------------------
writeLines(c(sprintf("run: %s", format(Sys.time())), R.version.string,
             sprintf("huge %s, igraph %s, readxl %s", packageVersion("huge"), packageVersion("igraph"), packageVersion("readxl")),
             sprintf("seeds: %s", paste(NETWORK_SEEDS, collapse = ", ")),
             sprintf("StARS: rep.num %d, thresh %.2f, nlambda %d", STARS_REPNUM, STARS_THRESH, NLAMBDA)),
           file.path(OUT, "run_info.txt"))
message("[done] R outputs in ", OUT, "  ->  next: python 01b_partitions_leiden.py")
