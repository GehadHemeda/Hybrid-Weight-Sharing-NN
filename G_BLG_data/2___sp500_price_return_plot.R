library(ggplot2)
library(patchwork)

df_close <- data.frame(
  Time = index(Cl(GSPC)),
  Close = as.numeric(Cl(GSPC))
)

df_ret <- data.frame(
  Time = index(rets),
  Return = as.numeric(rets)
)

start_year <- min(
  as.integer(format(df_close$Time, "%Y"))
)

end_year <- max(
  as.integer(format(df_close$Time, "%Y"))
)

start_date <- as.Date(
  paste0(start_year, "-01-01")
)

axis_start <- as.Date(
  paste0(start_year - 1, "-10-01")
)

axis_end <- as.Date(
  paste0(end_year, "-08-01")
)

x_breaks <- seq.Date(
  from = start_date,
  to = axis_end,
  by = "6 months"
)

x_minor_breaks <- seq.Date(
  from = start_date,
  to = axis_end,
  by = "3 months"
)

x_minor_breaks <- x_minor_breaks[
  !x_minor_breaks %in% x_breaks
]

common_theme <- theme_minimal(base_size = 10) +
  theme(
    plot.title = element_blank(),
    
    panel.grid.major.x = element_line(
      color = "grey90",
      linewidth = 0.25
    ),
    
    panel.grid.minor.x = element_line(
      color = "grey90",
      linewidth = 0.25
    ),
    
    panel.grid.major.y = element_line(
      color = "grey90",
      linewidth = 0.25
    ),
    
    panel.grid.minor.y = element_line(
      color = "grey94",
      linewidth = 0.20
    ),
    
    axis.title.x = element_text(
      size = 10.5,
      #face = "bold",
      color = "black",
      margin = margin(t = 2)
    ),
    
    axis.title.y = element_text(
      size = 10.5,
      #face = "bold",
      color = "black",
      margin = margin(r = 5)
    ),
    
    axis.text.x = element_text(
      size = 8,
      color = "grey35",
      margin = margin(t = 4)
    ),
    
    axis.text.y = element_text(
      size = 8,
      color = "grey35"
    ),
    
    plot.margin = margin(
      t = 5,
      r = 10,
      b = 5,
      l = 10
    ),
    
    aspect.ratio = 0.29
  )

p_close <- ggplot(
  df_close,
  aes(x = Time, y = Close)
) +
  geom_line(
    color = "black",
    linewidth = 0.22
  ) +
  labs(
    x = "Time",
    y = "S&P 500 Price"
  ) +
  scale_x_date(
    limits = c(axis_start, axis_end),
    breaks = x_breaks,
    minor_breaks = x_minor_breaks,
    date_labels = "%Y",
    expand = expansion(mult = c(0.015, 0.015))
  ) +
  scale_y_continuous(
    breaks = seq(2000, 7000, by = 1000),
    minor_breaks = seq(2000, 7000, by = 500)
  ) +
  common_theme

p_ret <- ggplot(
  df_ret,
  aes(x = Time, y = Return)
) +
  geom_line(
    color = "black",
    linewidth = 0.22
  ) +
  labs(
    x = "Time",
    y = "S&P 500 return"
  ) +
  scale_x_date(
    limits = c(axis_start, axis_end),
    breaks = x_breaks,
    minor_breaks = x_minor_breaks,
    date_labels = "%Y",
    expand = expansion(mult = c(0.015, 0.015))
  ) +
  scale_y_continuous(
    breaks = seq(-0.10, 0.10, by = 0.05),
    minor_breaks = seq(-0.125, 0.125, by = 0.025),
    labels = function(x) sprintf("%.2f", x)
  ) +
  common_theme

combined_plot <- p_close / p_ret +
  plot_layout(
    heights = c(1, 1)
  )

combined_plot