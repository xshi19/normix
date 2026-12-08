# Rscript compare.R fit|score WORKDIR, called by compare.py.
library(ghyp)
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L, args[1] %in% c("fit", "score"))
setwd(args[2])
data(smi.stocks)
returns <- 100 * as.matrix(smi.stocks[, c("Novartis", "CS", "Nestle")])
stopifnot(all(is.finite(returns)))
if (args[1] == "fit") {
    columns <- lapply(as.data.frame(returns), function(x) sprintf("%.17g", x))
    write.csv(as.data.frame(columns), "returns.csv", row.names = FALSE, quote = FALSE)
    writeLines(c(R.version.string, as.character(packageVersion("ghyp"))), "versions.txt")
}

# Interchange order is normix classical p, a, b, mu, gamma, Sigma (row-major).
write_params <- function(model, file) {
    q <- coef(model, type = "chi.psi")
    Sigma <- if (length(q$mu) == 1) q$sigma^2 else q$sigma
    writeLines(sprintf("%.17g", c(q$lambda, q$psi, q$chi, q$mu, q$gamma, t(Sigma))), file)
}

for (d in c(1L, 3L)) {
    x <- returns[, seq_len(d)]
    for (family in c("NIG", "GH")) {
        prefix <- paste0(family, d)
        if (args[1] == "fit") {
            common <- list(alpha.bar = 1, mu = colMeans(as.matrix(x)),
                           sigma = if (d == 1) sd(x) else cov(x), gamma = numeric(d))
            is_nig <- family == "NIG"
            if (!is_nig) common$lambda <- 1
            start <- do.call(if (is_nig) NIG else ghyp, common)
            write_params(start, paste0(prefix, "-start.txt"))
            fit_fun <- if (d == 1) {
                if (is_nig) fit.NIGuv else fit.ghypuv
            } else {
                if (is_nig) fit.NIGmv else fit.ghypmv
            }
            timer <- system.time(
                fitted <- do.call(fit_fun, c(list(data = x, silent = TRUE), common))
            )
            info <- ghyp.fit.info(fitted)
            write_params(fitted, paste0(prefix, "-R.txt"))
            write.csv(data.frame(seconds = unname(timer["elapsed"]),
                                 n_iter = info$n.iter, converged = info$converged,
                                 error_code = info$error.code,
                                 ll = sprintf("%.17g", sum(dghyp(x, fitted, logvalue = TRUE)))),
                      paste0(prefix, "-R.csv"), row.names = FALSE)
        } else {
            for (run in c("python", "tight")) {
                v <- scan(paste0(prefix, "-", run, ".txt"), quiet = TRUE)
                sigma <- matrix(tail(v, d*d), nrow = d, byrow = TRUE)
                model <- ghyp(lambda = v[1], psi = v[2], chi = v[3],
                              mu = v[3 + seq_len(d)], gamma = v[3 + d + seq_len(d)],
                              sigma = if (d == 1) sqrt(sigma[1]) else sigma)
                ll <- sum(dghyp(x, model, logvalue = TRUE))
                writeLines(sprintf("%.17g", ll), paste0(prefix, "-", run, "-cross.txt"))
            }
        }
    }
}
