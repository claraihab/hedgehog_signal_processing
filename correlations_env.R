#correlations


library(tidyverse)
library(lubridate)
library(zoo)
library(ggplot2)
library(dplyr)


tz_local <- "Europe/Berlin"
start <- ymd_hms("2026-02-20 09:42:06", tz = tz_local) %>% with_tz("UTC")   # now 08:42:06 UTC, closest to radar


df_inside <- read_csv("D:/igel/SD-Card - ohne/H-BOX.csv") %>%
  mutate(datetime = dmy_hms(paste(Date, Time), tz = tz_local) %>% with_tz("UTC")) %>%
  arrange(datetime) %>%
  mutate(temp_smooth = rollmedian(Temp, 3, fill = NA, align = "center"))


df_outside <- read_csv("D:/igel/Igel-Außentemp.csv") %>%
  mutate(datetime = dmy_hms(paste(Datum, Zeit), tz = tz_local) %>% with_tz("UTC")) %>%
  arrange(datetime)


inside_subset <- df_inside %>%
  filter(between(datetime, start, max(df_inside$datetime))) #every 5 minutes


outside_subset <- df_outside %>%
  filter(between(datetime, start, max(df_outside$datetime))) #every minute


#sum each 5 
in5 <- inside_subset %>%
  mutate(t5 = floor_date(datetime, "5 minutes")) %>%
  group_by(t5) %>%
  summarise(CO2_in  = mean(CO2),
            Temp_in = mean(Temp),
            Hum_in  = mean(Hum))


out5 <- outside_subset %>%
  mutate(t5 = floor_date(datetime, "5 minutes")) %>%
  group_by(t5) %>%
  summarise(across(where(is.numeric), ~ mean(.x, na.rm = TRUE), .names = "{.col}_out"))

names(out5)   # check: these should be your outside variables (plus t5)
names(in5)

out5 <- out5 %>%
  rename(Temp_out  = `Temperatur[°C]_out`,
         Hum_out   = `rel.Feuchte[%]_out`,
         Light_out = `Beleuch.Stärke[lx]_out`)

env <- inner_join(in5, out5, by = "t5")

cm <- cor(env %>% select(-c(t5, 'Barom.Druck[hPa]_out')), method = "spearman", use = "pairwise.complete.obs")


inside  <- c("CO2_in", "Temp_in", "Hum_in")
outside <- c("Temp_out", "Hum_out", "Light_out")

cm[inside, inside]
cm[outside, outside]
cm[inside, outside]


# SCATTER PLOT: Temperature vs. Humidity

ggplot(inside_subset, aes(x = Temp, y = Hum)) +
  geom_point(color = "purple", alpha = 0.4) +
  geom_smooth(method = "loess", color = "darkblue", se = FALSE, linetype = "dashed") +
  labs(
    title = "Inside Temperature vs. Humidity",
    subtitle = "Line shows local trend (loess) to check for non-linearity",
    x = "Temperature [°C]",
    y = "Relative Humidity [%]"
  ) +
  theme_minimal()


# Temperature distribution
ggplot(inside_subset, aes(x = Temp)) +
  geom_histogram(bins = 30, fill = "tomato", color = "black", alpha = 0.7) +
  labs(title = "Distribution of Inside Temperature", x = "Temperature [°C]", y = "Count") +
  theme_minimal()

# Humidity distribution
ggplot(inside_subset, aes(x = Hum)) +
  geom_histogram(bins = 30, fill = "dodgerblue", color = "black", alpha = 0.7) +
  labs(title = "Distribution of Inside Humidity", x = "Relative Humidity [%]", y = "Count") +
  theme_minimal()


