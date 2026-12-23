from nba_api.stats.endpoints import playercareerstats
from nba_api.stats.static import players, teams
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import time

# MJ_id = players.find_players_by_full_name("Michael Jordan")
# print(MJ_id)

career = playercareerstats.PlayerCareerStats(player_id=893)

reg_season = career.career_totals_regular_season.get_data_frame(timeout=120)
time.sleep(15)
# post_season = career.career_totals_post_season.get_data_frame(timeout=60)

print(reg_season.tail(5))
