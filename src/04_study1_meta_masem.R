# Step 04 (Study 1 — R Companion): 3-Level REML Meta-Analysis + CR2 + metaSEM TSSEM
# Run in Colab (R runtime) or local R after populating:
#   literature/extracted_effects.csv      (columns: study_id, effect_id, hedges_g, vi, domain)
#   literature/extracted_correlations.csv (columns: study_id, n, var1, var2, r)

suppressPackageStartupMessages({
  library(metafor)
  library(clubSandwich)
  library(metaSEM)
})

dir.create("audited_outputs/tables", recursive = TRUE, showWarnings = FALSE)
dir.create("audited_outputs/figures", recursive = TRUE, showWarnings = FALSE)

# 1. Three-level REML meta-analysis with CR2 cluster-robust SEs
effects_path <- "literature/extracted_effects.csv"
if (file.exists(effects_path)) {
  eff <- read.csv(effects_path, stringsAsFactors = FALSE)
  m3 <- rma.mv(
    yi = hedges_g,
    V = vi,
    random = ~ 1 | study_id / effect_id,
    data = eff,
    method = "REML"
  )
  cr2_res <- clubSandwich::coef_test(m3, vcov = "CR2")
  out_tbl <- data.frame(
    term = rownames(cr2_res),
    estimate = cr2_res$beta,
    se_cr2 = cr2_res$SE,
    t_stat = cr2_res$tstat,
    df_satt = cr2_res$df_Satt,
    p_value = cr2_res$p_Satt,
    sigma2_study = m3$sigma2[1],
    sigma2_effect = m3$sigma2[2],
    Q = m3$QE,
    Q_pval = m3$QEp
  )
  write.csv(out_tbl, "audited_outputs/tables/study1_3level_cr2.csv", row.names = FALSE)
  message("[04_study1_meta_masem.R] Saved study1_3level_cr2.csv")
}

# 2. Two-Stage Structural Equation Modeling (TSSEM)
corr_path <- "literature/extracted_correlations.csv"
if (file.exists(corr_path)) {
  cdf <- read.csv(corr_path, stringsAsFactors = FALSE)
  vars <- c("label", "effort", "creativity", "narrativity", "eval")
  studies <- unique(cdf$study_id)
  corr_list <- list()
  n_vec <- numeric(0)

  for (sid in studies) {
    sub <- cdf[cdf$study_id == sid, ]
    mat <- matrix(NA_real_, nrow = length(vars), ncol = length(vars), dimnames = list(vars, vars))
    diag(mat) <- 1.0
    for (i in seq_len(nrow(sub))) {
      v1 <- sub$var1[i]; v2 <- sub$var2[i]; r <- sub$r[i]
      if (v1 %in% vars && v2 %in% vars) {
        mat[v1, v2] <- r
        mat[v2, v1] <- r
      }
    }
    corr_list[[sid]] <- mat
    n_vec <- c(n_vec, as.numeric(sub$n[1]))
  }

  stage1 <- tssem1(corr_list, n_vec, method = "REM", RE.type = "Diag")
  A1 <- create.mxMatrix(
    c(0, 0, 0, 0, 0,
      "0.2*a1", 0, 0, 0, 0,
      "0.2*a2", 0, 0, 0, 0,
      "0.2*a3", 0, 0, 0, 0,
      "0.2*c_prime", "0.2*b1", "0.2*b2", "0.2*b3", 0),
    ncol = 5, nrow = 5, byrow = TRUE, name = "A1",
    dimnames = list(vars, vars)
  )
  S1 <- create.mxMatrix(
    c(1, 0, 0, 0, 0,
      0, "0.8*v1", "0.1*c12", "0.1*c13", 0,
      0, "0.1*c12", "0.8*v2", "0.1*c23", 0,
      0, "0.1*c13", "0.1*c23", "0.8*v3", 0,
      0, 0, 0, 0, "0.6*v4"),
    ncol = 5, nrow = 5, byrow = TRUE, name = "S1",
    dimnames = list(vars, vars)
  )
  stage2 <- tssem2(
    stage1, Amatrix = A1, Smatrix = S1,
    intervals.type = "LB",
    mx.algebras = list(
      ind_effort = mxAlgebra(a1 * b1, name = "ind_effort"),
      ind_creativity = mxAlgebra(a2 * b2, name = "ind_creativity"),
      ind_narrativity = mxAlgebra(a3 * b3, name = "ind_narrativity")
    )
  )
  s2_sum <- summary(stage2)
  write.csv(as.data.frame(s2_sum$coefficients), "audited_outputs/tables/study1_tssem_r_coefficients.csv", row.names = TRUE)
  message("[04_study1_meta_masem.R] Saved study1_tssem_r_coefficients.csv")
}
