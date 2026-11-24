********************************************************************************
* Random-effects meta-analysis of the internal-external cross-validation results
*
* Pools the per-region estimates exported by notebook 3 (results/iecv_<outcome>.csv)
* with a random-effects model (REML) and Hartung-Knapp-Sidik-Jonkman confidence
* intervals, and draws one forest plot per outcome, model and metric (as in Fig. 1).
*
* Requirements: Stata 16 or later and the user-written command -metan-
*     ssc install metan
* Run from the repository root:  do stata/meta_analysis.do
*
* Notebook 3 computes the same pooled estimates in Python (results/iecv_pooled.csv).
********************************************************************************

clear all
set more off

local outcomes  C2 C3 C4
local models    Logit CatBoostClassifier TMClassifier
local metrics   roc_auc f1_weighted mcc

foreach outcome of local outcomes {
    import delimited "results/iecv_`outcome'.csv", clear varnames(1)

    foreach model of local models {
        foreach metric of local metrics {
            if "`metric'" == "roc_auc"     local label "AUC"
            if "`metric'" == "f1_weighted" local label "F1-score"
            if "`metric'" == "mcc"         local label "Matthews corr. coef."

            metan `metric' `metric'_se if model == "`model'",           ///
                lcols(region) effect(`label') model(reml, hksj) rfdist  ///
                hetinfo(isq)                                            ///
                forestplot(graphregion(fcolor(white)) nulloff           ///
                    title("`model': `outcome' vs. C1", size(medium))    ///
                    note("Random-effects model (REML) with Hartung-Knapp-Sidik-Jonkman CI"))

            graph export "figures/stata_meta_`model'_`outcome'_`metric'.png", replace width(2000)
        }
    }
}
