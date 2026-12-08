# From the repository root: R_LIBS_USER=~/Rlib Rscript benchmarks/ghyp_comparison/generate_fixture.R
# The fixture records dghyp(logvalue=TRUE) and the three coef() representations of each law.
library(ghyp)

# Keep full double precision in the numeric scalars, vectors and matrices from coef().
numeric_json <- function(x) {
    if (is.matrix(x)) {
        rows <- apply(x, 1, function(row) paste(sprintf("%.17g", row), collapse = ", "))
        return(paste0("[[", paste(rows, collapse = "], ["), "]]"))
    }
    values <- sprintf("%.17g", x)
    if (length(values) == 1) values else paste0("[", paste(values, collapse = ", "), "]")
}
object_json <- function(fields) {
    paste0("{", paste(sprintf('"%s": %s', names(fields), fields), collapse = ", "), "}")
}

cases <- list()
for (d in 1:2) {
    normal <- if (d == 1) {
        list(mu = 0.3, sigma = 1.4, gamma = -0.45)
    } else {
        list(mu = c(0.3, -0.6), sigma = matrix(c(1.8, 0.4, 0.4, 0.9), 2),
             gamma = c(-0.45, 0.2))
    }
    axis <- c(-2.5, -0.8, 0, 1.1, 2.7)
    x <- if (d == 1) axis else as.matrix(expand.grid(axis, axis))
    models <- list(
        GH = do.call(ghyp, c(list(lambda = 0.8, chi = 0.9, psi = 2.3), normal)),
        NIG = do.call(NIG, c(list(chi = 1.2, psi = 2.1), normal)),
        VG = do.call(VG, c(list(lambda = 1.7, psi = 2.8), normal)),
        t = do.call(student.t, c(list(nu = 6.5, chi = 3.2), normal)),
        hyp = do.call(hyp, c(list(chi = 0.75, psi = 1.9), normal))
    )
    for (family in names(models)) {
        model <- models[[family]]
        logpdf <- dghyp(x, model, logvalue = TRUE)
        fields <- list(x = numeric_json(x), logpdf = numeric_json(logpdf))
        for (type in c("chi.psi", "alpha.bar", "alpha.delta")) {
            params <- coef(model, type = type)
            rebuilt <- do.call(if (type == "alpha.delta") ghyp.ad else ghyp, params)
            stopifnot(max(abs(dghyp(x, rebuilt, logvalue = TRUE) - logpdf)) < 1e-10)
            fields[[type]] <- object_json(lapply(params, numeric_json))
        }
        cases[[paste0(family, d)]] <- object_json(fields)
    }
}
rows <- sprintf('  "%s": %s', names(cases), cases)
writeLines(c("{", paste(rows, collapse = ",\n"), "}"), "tests/data/ghyp_logpdf.json")
