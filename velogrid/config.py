"""All model parameters decided in Phase 1 (stylised values, not real data)."""

# name: (zone type, demand intercept a_v, equity priority, latitude, longitude)
ZONES = {
    "Trindade":   ("central",      175, False, 41.153, -8.610),
    "Aliados":    ("central",      170, False, 41.148, -8.611),
    "Boavista":   ("central",      160, False, 41.159, -8.631),
    "Asprela":    ("intermediate", 150, False, 41.181, -8.601),
    "Campanha":   ("central",      145, True,  41.149, -8.586),
    "Matosinhos": ("intermediate", 140, False, 41.184, -8.690),
    "Bonfim":     ("intermediate", 130, False, 41.146, -8.597),
    "Maia":       ("peripheral",   115, False, 41.235, -8.620),
    "Aldoar":     ("peripheral",   110, True,  41.169, -8.668),
    "Rio Tinto":  ("peripheral",   105, True,  41.178, -8.558),
}
CENTRAL_ZONES = ["Trindade", "Aliados", "Boavista"]   # PAER denominator
PRIORITY_ZONES = ["Campanha", "Aldoar", "Rio Tinto"]   # PAER numerator
HUB = "Trindade"                                       # centre of the radial network

# Market (class baseline, scaled to 10 zones)
B_ZONE = 0.5            # demand slope per zone = 0.05 x 10
C1, C2 = 35.0, 45.0     # marginal costs: VeloGrid, MetroMove (EUR/vehicle-month)
FLEET_CAP = 1400        # total vehicles, both firms
DISCOUNT_THRESHOLD = 750
SOCIAL_DISCOUNT = 0.15

# Equity guardrail
PAER_THRESHOLDS = [0.80, 0.90, 0.95]
PAER_DEFAULT = 0.90

# Network
SCOOTER_SPEED_KMH = 15  # turns distance into travel time
SMALL_WORLD_K = 3       # nearest neighbours per zone
SMALL_WORLD_P = 0.1     # rewiring probability
SEED = 42               # same random choices on every run

# Commuters (Phase 4) - residents per zone are proportional to demand
N_COMMUTERS = 500

# Regulator (Phase 3.3)
HHI_DOMINANCE = 6250        # HHI above this = one firm has more than 75% of a zone
HUB_BETWEENNESS = 0.15      # zones at/above this betweenness count as "transfer hubs"