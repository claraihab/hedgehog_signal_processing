library(tidyverse)
library(lme4)
library(lmerTest)
library(ggeffects)
library(patchwork)
library(performance)

setwd("~/GitHub/hedgehog_signal_processing")
df <- read_csv("master_tableA.csv")

summary(df)

# Color palette (names must match the State values in the data)
forest_palette <- c("aroused" = "#f02727", "hibernating" = "#178d97")

model_cols <- c("Heart_Rate_BPM", "Heart_Valid", "Heart_ValidSNR",
                "Breath_ValidSNR", "Breath_Valid", "Breathing_Rate_BPM", "Breath_Timestamp_s",
                "Box_Temp_C", "State", "Recording", "Intervention_Day",
                "CO2_ppm", "Timestamp_UTC", "Timestamp", "Transition")

df_clean <- df %>%
  select(any_of(model_cols)) %>%
  mutate(
    State = factor(State, levels = c("aroused", "hibernating")),
    Intervention_Day = factor(Intervention_Day,
                              levels = c(FALSE, TRUE),
                              labels = c("No", "Yes"))
  ) %>%
  filter(!is.na(State))    # drops any other state values

table(df_clean$State)
table(df_clean$Intervention_Day, useNA = "ifany")

# Center temperature
df_clean <- df_clean %>%
  mutate(Box_Temp_C_c = Box_Temp_C - mean(Box_Temp_C, na.rm = TRUE))


# Split by state and apply specific thinning for hibernating data
df_aro <- df_clean %>% filter(State == "aroused")
df_hib_base <- df_clean %>% filter(State == "hibernating")

library(lme4)

# Fit a model on the UNTHINNED hibernation heart rate data
df_hib_unthinned <- df_hib_base %>% group_by(Recording) %>% arrange(Timestamp)
fit_unthinned <- lmer(Heart_Rate_BPM ~ Box_Temp_C_c + (1 | Recording), data = df_hib_unthinned)

# Extract residuals
df_hib_unthinned$residuals <- residuals(fit_unthinned)

# 3. Check ACF for a single representative recording (e.g., the first recording)
first_rec <- unique(df_hib_unthinned$Recording)[6]
rec_data <- df_hib_unthinned %>% filter(Recording == first_rec)
acf(rec_data$residuals, main = paste("ACF of Unthinned Residuals (Recording:", first_rec, ")"))

# 2. Distinct breathing rate for hibernation (distinct by Breath_Timestamp_s)
df_hib_br <- df_hib_base %>%
  distinct(Recording, Breath_Timestamp_s, .keep_all = TRUE)

df_hib_hr <- df_hib_base %>%
  group_by(Recording) %>%
  arrange(Timestamp) %>%
  ungroup()


# Linear models
fit_hib_hr_lin <- lmer(Heart_Rate_BPM      ~ Box_Temp_C_c + (1 | Recording), data = df_hib_hr)
fit_hib_br_lin <- lmer(Breathing_Rate_BPM  ~ Box_Temp_C_c + (1 | Recording), data = df_hib_br)
fit_aro_hr_lin <- lmer(Heart_Rate_BPM      ~ Box_Temp_C_c + (1 | Recording), data = df_aro)
fit_aro_br_lin <- lmer(Breathing_Rate_BPM  ~ Box_Temp_C_c + (1 | Recording), data = df_aro)


summary(fit_hib_br_lin); summary(fit_hib_hr_lin)
summary(fit_aro_br_lin); summary(fit_aro_hr_lin)

# Quadratic models
fit_hib_hr <- lmer(Heart_Rate_BPM      ~ Box_Temp_C_c + I(Box_Temp_C_c^2) + (1 | Recording), data = df_hib_hr)
fit_hib_br <- lmer(Breathing_Rate_BPM  ~ Box_Temp_C_c + I(Box_Temp_C_c^2) + (1 | Recording), data = df_hib_br)
fit_aro_hr <- lmer(Heart_Rate_BPM      ~ Box_Temp_C_c + I(Box_Temp_C_c^2) + (1 | Recording), data = df_aro)
fit_aro_br <- lmer(Breathing_Rate_BPM  ~ Box_Temp_C_c + I(Box_Temp_C_c^2) + (1 | Recording), data = df_aro)

check_collinearity(fit_hib_hr)


# Linear vs. quadratic (likelihood-ratio test + AIC)
anova(fit_hib_hr_lin, fit_hib_hr)
anova(fit_hib_br_lin, fit_hib_br)
anova(fit_aro_hr_lin, fit_aro_hr)
anova(fit_aro_br_lin, fit_aro_br)

# Lookup: keys must match paste0(outcome_var, "_", state) in the function
models_lookup <- list(
  "Heart_Rate_BPM_hibernating"     = fit_hib_hr,
  "Heart_Rate_BPM_aroused"         = fit_aro_hr,
  "Breathing_Rate_BPM_hibernating" = fit_hib_br,
  "Breathing_Rate_BPM_aroused"     = fit_aro_br
)


pred_palette <- c(
  "Heart_Rate_BPM|hibernating"     = "#fcb4b4",
  "Heart_Rate_BPM|aroused"         = "#f02727",
  "Breathing_Rate_BPM|hibernating" = "#b4d9dc",
  "Breathing_Rate_BPM|aroused"     = "#178d97"
)

plot_lmm_grid_panel <- function(outcome_var, outcome_label, pred_var, pred_label) {
  
  m_hib <- models_lookup[[paste0(outcome_var, "_hibernating")]]
  m_aro <- models_lookup[[paste0(outcome_var, "_aroused")]]
  stopifnot(!is.null(m_hib), !is.null(m_aro))    # clear error if a key doesn't match
  
  pred_hib <- ggpredict(m_hib, terms = paste0(pred_var, " [all]")) %>%
    as_tibble() %>% mutate(State = "hibernating")
  pred_aro <- ggpredict(m_aro, terms = paste0(pred_var, " [all]")) %>%
    as_tibble() %>% mutate(State = "aroused")
  
  # Combine predictions and create fill_key
  pred_combined <- bind_rows(pred_aro, pred_hib) %>%
    mutate(
      State = factor(State, levels = c("aroused", "hibernating")),
      fill_key = paste(outcome_var, State, sep = "|")
    ) %>%
    drop_na(x, predicted, conf.low, conf.high)
  
  # Extract raw data and create fill_key
  raw_data <- df_clean %>%
    filter(!is.na(.data[[outcome_var]]), !is.na(.data[[pred_var]])) %>%
    select(Outcome_Val = all_of(outcome_var), Pred_Val = all_of(pred_var), State) %>%
    mutate(fill_key = paste(outcome_var, State, sep = "|"))
  
  ggplot() +
    geom_point(data = raw_data,
               aes(x = Pred_Val, y = Outcome_Val, color = fill_key),
               alpha = 0.20, size = 2, stroke = 0) +
    geom_ribbon(data = pred_combined,
                aes(x = x, ymin = conf.low, ymax = conf.high, fill = fill_key, group = State),
                alpha = 0.30) +
    geom_line(data = pred_combined,
              aes(x = x, y = predicted, color = fill_key, group = State),
              linewidth = 1.1) +
    facet_wrap(~ State, scales = "free") +
    scale_color_manual(values = pred_palette) +
    scale_fill_manual(values = pred_palette) +
    labs(title = paste(outcome_label, "vs.", pred_label),
         x = paste(pred_label, "(Centered)"),
         y = outcome_label) +
    theme_minimal(base_size = 12) +
    theme(legend.position  = "none",
          panel.grid.minor = element_blank(),
          strip.text       = element_text(face = "bold", size = 13),
          plot.title       = element_text(face = "bold", size = 14),
          axis.title       = element_text(face = "bold", size = 15))
}
p2_br_tmp <- plot_lmm_grid_panel("Breathing_Rate_BPM", "Breathing Rate (breaths/min)", "Box_Temp_C_c", "Box Temperature (°C)")
p2_hr_tmp <- plot_lmm_grid_panel("Heart_Rate_BPM", "Heart Rate (bpm)", "Box_Temp_C_c", "Box Temperature (°C)")

grid_2x2 <- (p2_br_tmp / p2_hr_tmp) +
  plot_annotation(
    title = "Linear Mixed Model Fitted Responses For Temperature",
    theme = theme(plot.title = element_text(face = "bold", size = 10))
  )

ggsave("lmm_temperature_fitted_functions_column_grid.png", grid_2x2,
       width = 12, height = 12, dpi = 300)




models_all <- list(
  "Heart rate (BPM)|hibernating"         = fit_hib_hr,
  "Heart rate (BPM)|aroused"             = fit_aro_hr,
  "Breathing rate (breaths/min)|hibernating" = fit_hib_br,
  "Breathing rate (breaths/min)|aroused"     = fit_aro_br
)

tidy_temp <- function(models, dataset) {
  map(models, function(m) {
    cs <- coef(summary(m))
    tibble(
      term      = rownames(cs),
      estimate  = cs[, "Estimate"],
      std.error = cs[, "Std. Error"],
      conf.low  = estimate - 1.96 * std.error,
      conf.high = estimate + 1.96 * std.error
    )
  }) %>%
    bind_rows(.id = "model") %>%
    filter(term != "(Intercept)") %>%
    separate(model, into = c("Outcome", "State"), sep = "\\|") %>%
    mutate(
      Dataset = dataset,
      State   = factor(State, levels = c("aroused", "hibernating")),
      term    = recode(term,
                       "Box_Temp_C_c"       = "Temperature (linear, per °C)",
                       "I(Box_Temp_C_c^2)" = "Temperature² (quadratic, per °C²)")
    )
}
forest_all <- tidy_temp(models_all, "all windows")

p_forest <- ggplot(forest_all, aes(x = estimate, y = State, color = State)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_pointrange(aes(xmin = conf.low, xmax = conf.high), linewidth = 0.8) +
  facet_grid(Outcome ~ term, scales = "free_x") +
  scale_color_manual(values = forest_palette) +
  labs(x = "Coefficient estimate (95% Wald CI)", y = NULL,
       title = "Box temperature effects on heart and breathing rate") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none",
        panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold"),
        plot.title = element_text(face = "bold", size = 13))

ggsave("forest_box_temp.png", p_forest, width = 11, height = 5, dpi = 300)

##################
# with only valid 
############

# sample sizes of the valid subset (hibernating only)
df_hib_hr %>%
  summarise(n = n(),
            heart_valid_n   = sum(Heart_Valid  %in% TRUE),
            heart_valid_rec = n_distinct(Recording[Heart_Valid  %in% TRUE]))

df_hib_br %>%
  summarise(n = n(),
            breath_valid_n   = sum(Breath_Valid %in% TRUE),
            breath_valid_rec = n_distinct(Recording[Breath_Valid %in% TRUE]))

# valid-only refits
fit_hib_hr_v <- update(fit_hib_hr, data = filter(df_hib_hr, Heart_Valid  %in% TRUE))
fit_hib_br_v <- update(fit_hib_br, data = filter(df_hib_br, Breath_Valid %in% TRUE))

summary(fit_hib_hr_v)
summary(fit_hib_br_v)

models_valid <- list(
  "Heart rate (BPM)|hibernating"             = fit_hib_hr_v,
  "Breathing rate (breaths/min)|hibernating" = fit_hib_br_v
)

models_valid
forest_both <- bind_rows(forest_all, tidy_temp(models_valid, "valid only"))

mods <- list(hib_hr = fit_hib_hr, hib_br = fit_hib_br, aro_hr = fit_aro_hr, aro_br = fit_aro_br)
sapply(mods, nobs)
sapply(mods, isSingular)
lapply(mods, icc)

at_pts <- function(d) round(c(min(d$Box_Temp_C_c, na.rm = TRUE), 0, max(d$Box_Temp_C_c, na.rm = TRUE)), 1)

pred_tab <- function(m, d) {
  pts <- at_pts(d)
  ggpredict(m, terms = paste0("Box_Temp_C_c [", paste(pts, collapse = ", "), "]")) %>%
    as_tibble() %>% select(x, predicted, conf.low, conf.high) %>% mutate(across(everything(), ~round(.x, 2)))
}

pred_tab(fit_hib_br, df_hib_br); pred_tab(fit_hib_hr, df_hib_hr)
pred_tab(fit_aro_br, df_aro); pred_tab(fit_aro_hr, df_aro)

# where the aroused breathing curve bottoms out
-fixef(fit_aro_br)[2] / (2 * fixef(fit_aro_br)[3])

forest_plot_df <- forest_both %>%
  mutate(
    State   = factor(State, levels = c("hibernating", "aroused")),
    Outcome = factor(Outcome, levels = c("Breathing rate (breaths/min)", "Heart rate (BPM)")),
    Dataset = factor(Dataset, levels = c("valid only", "all windows")),
    term    = factor(term, levels = c("Temperature (linear, per °C)",
                                      "Temperature² (quadratic, per °C²)"))
  ) %>%
  arrange(Outcome, State) %>%
  mutate(Panel = fct_inorder(paste(Outcome, State, sep = " – ")))

p_compare <- ggplot(forest_plot_df, aes(x = estimate, y = Dataset, color = State, shape = Dataset)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_pointrange(aes(xmin = conf.low, xmax = conf.high), linewidth = 0.8, size = 0.6) +
  facet_wrap(~ Panel + term, ncol = 2, scales = "free") +
  scale_color_manual(values = forest_palette) +
  scale_y_discrete(expand = expansion(add = 0.5)) +
  labs(x = "Coefficient estimate (95% Wald CI)", y = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position    = "none",
        panel.grid.minor   = element_blank(),
        panel.grid.major.y = element_blank(),
        strip.text         = element_text(face = "bold", size = 9),
        panel.spacing      = unit(0.8, "lines"))

ggsave("forest_box_temp_all_vs_valid.png", p_compare, width = 9, height = 6, dpi = 300)

models_lookup2 <- list(
  "Breathing_Rate_BPM_hibernating_linear" = fit_hib_br_lin,
  "Breathing_Rate_BPM_hibernating"        = fit_hib_br,
  "Breathing_Rate_BPM_hibernating_valid"  = fit_hib_br_v
)

m_all <- models_lookup2[["Breathing_Rate_BPM_hibernating"]]
m_val <- models_lookup2[["Breathing_Rate_BPM_hibernating_valid"]]
m_lin <- models_lookup2[["Breathing_Rate_BPM_hibernating_linear"]]

round(coef(summary(m_all)), 4)
round(coef(summary(m_val)), 4)
anova(m_lin, m_all)
icc(m_all)

#######
# Histogram summary plot
#######
hist_dat <- bind_rows(
  df_hib_hr %>%
    transmute(State, Metric = "Heart Rate (bpm)", value = Heart_Rate_BPM, edge_free = Heart_Valid %in% TRUE),
  df_hib_br %>%
    transmute(State, Metric = "Breathing Rate (bpm)", value = Breathing_Rate_BPM, edge_free = Breath_Valid %in% TRUE),
  df_aro %>%
    transmute(State, Metric = "Heart Rate (bpm)", value = Heart_Rate_BPM, edge_free = NA),
  df_aro %>%
    transmute(State, Metric = "Breathing Rate (bpm)", value = Breathing_Rate_BPM, edge_free = NA)
) %>%
  mutate(
    panel = paste0(Metric, " — ", tools::toTitleCase(as.character(State))),
    panel = factor(panel, levels = c(
      "Heart Rate (bpm) — Hibernating",
      "Breathing Rate (bpm) — Hibernating",
      "Heart Rate (bpm) — Aroused",
      "Breathing Rate (bpm) — Aroused"
    )),
    fill_key = paste(Metric, State, sep = "|")
  )

fill_cols <- c(
  "Heart Rate (bpm)|hibernating"          = "#fcb4b4",
  "Heart Rate (bpm)|aroused"              = "#f02727",
  "Breathing Rate (bpm)|hibernating"      = "#b4d9dc",
  "Breathing Rate (bpm)|aroused"          = "#178d97"
)

p_hist <- ggplot(hist_dat, aes(value)) +
  geom_histogram(aes(fill = fill_key), bins = 40, alpha = 0.7, color = "black", linewidth = 0.2) +
  geom_histogram(data = filter(hist_dat, edge_free %in% TRUE),
                 bins = 40, fill = NA, color = "black", linewidth = 0.6) +
  facet_wrap(vars(panel), scales = "free", ncol = 2) +
  scale_fill_manual(values = fill_cols) +
  scale_x_continuous(n.breaks = 6) +
  scale_y_continuous(n.breaks = 6) +
  guides(fill = "none") +
  labs(x = NULL, y = "Count", title = NULL) +
  theme_minimal(base_size = 12) +
  theme(
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    axis.title.x = element_blank()
  )

ggsave("summary_histo.png", p_hist, width = 10, height = 8, dpi = 300)

datasets <- list(
  "Heart_Rate_BPM|hibernating|all windows"     = df_hib_hr,
  "Heart_Rate_BPM|hibernating|edge-free"        = filter(df_hib_hr, Heart_Valid %in% TRUE),
  "Breathing_Rate_BPM|hibernating|all windows" = df_hib_br,
  "Breathing_Rate_BPM|hibernating|edge-free"   = filter(df_hib_br, Breath_Valid %in% TRUE),
  "Heart_Rate_BPM|aroused|all windows"         = df_aro,
  "Breathing_Rate_BPM|aroused|all windows"     = df_aro
)

walk2(fits, names(fits), ~ {
  cat("\n=====", .y, "=====\n")
  print(summary(.x$quad))
})


coef_tab <- function(m, label) {
  as_tibble(coef(summary(m)), rownames = "term") %>%
    transmute(Data = label, term, Estimate, SE = `Std. Error`, df)
}

compare_edge <- function(outcome) {
  m_all  <- fits[[paste0(outcome, "|hibernating|all windows")]]$quad
  m_edge <- fits[[paste0(outcome, "|hibernating|edge-free")]]$quad
  bind_rows(coef_tab(m_all,  paste0("all windows (n = ", nobs(m_all),  ")")),
            coef_tab(m_edge, paste0("edge-free (n = ",   nobs(m_edge), ")")))
}

compare_edge("Heart_Rate_BPM")
compare_edge("Breathing_Rate_BPM")


pred_edge <- function(outcome, d_edge) {
  pts <- round(range(d_edge$Box_Temp_C_c, na.rm = TRUE), 1)
  pts <- c(pts[1], 0, pts[2])
  m_all  <- fits[[paste0(outcome, "|hibernating|all windows")]]$quad
  m_edge <- fits[[paste0(outcome, "|hibernating|edge-free")]]$quad
  f <- function(m, lab) ggpredict(m, terms = paste0("Box_Temp_C_c [", paste(pts, collapse = ", "), "]")) %>%
    as_tibble() %>% transmute(Data = lab, Temp_c = x, predicted, conf.low, conf.high)
  bind_rows(f(m_all, "all windows"), f(m_edge, "edge-free")) %>%
    mutate(across(where(is.numeric), ~ round(.x, 2)))
}

pred_edge("Heart_Rate_BPM",     filter(df_hib_hr, Heart_Valid  %in% TRUE))
pred_edge("Breathing_Rate_BPM", filter(df_hib_br, Breath_Valid %in% TRUE))

 

summary(fit_hib_br); summary(fit_hib_hr)
summary(fit_aro_br); summary(fit_aro_hr)

citation("survival")