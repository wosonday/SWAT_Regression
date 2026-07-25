import pandas as pd
from IPython.lib.pretty import Printable
from spyswat import SWATProject
from pathlib import Path

PARENT = Path('results')

MODELS = {
#     "ht_Chu": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_HT_0006.csv",
#     "ma_CamThuy":  r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_MA_0001.csv",
#     "sk_AnHoa": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_SK_0002.csv",
#     "sd_TaLai": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_SD_0006.csv",
#     "ba_CungSon": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_BA_0003.csv"
# }

    "ht_Chu":  r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_HT_0006.csv",
    "ca_QuyChau":r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_CA_0005.csv",
    "mk_BanYen": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_MK_0002.csv",
    "sd_TaLai":  r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_SD_0006.csv",
    "ba_CungSon": r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_BA_0003.csv",
}

df_nse = pd.read_csv('vietnam_basin_nse_matched.csv')


results = []
for model, obs_path in MODELS.items():
    name = Path(obs_path).stem
    files = list(PARENT.glob(f"*{model}*"))

    idx = df_nse.loc[df_nse["stationID"] == name]

    START = f"{idx['min_year'].iat[0]}-01-01"
    END = f"{idx['max_year'].iat[0]}-12-31"

    print(START, END)
    sim = pd.read_csv(files[0], index_col=0, parse_dates=True)
    obs = pd.read_csv(obs_path, index_col=0, parse_dates=True)

    # print(sim)
    # print(obs)
    sim = sim.loc[START:END]
    obs = obs.loc[START:END]
    project =  SWATProject(
        txinout_dir=r'D:\Project\2025_NAFOSTED\SWAT\pomore/pomore/Scenarios/Default/TxtInOut',
        working_dir = r'SWAT/pomore/txtinout',
        swat_exe=r"D:\RSWAT\_SWAT_RUN\Rev_695_64rel.exe",
        param_file=r"D:\RSWAT\swatParam.txt",
        n_parallel=1
        )

    print(model)
    print("sim:", sim.shape, sim.index.min(), sim.index.max())
    print("obs:", obs.shape, obs.index.min(), obs.index.max())


    print("=========", model, "=========")
    stats = project.Statistic.calculate_statistics(obs, sim)
    rating = project.Statistic.evaluate_performance(obs, sim)

    print(f"NSE  = {stats['nse']:.3f}  → {rating['nse']}")
    print(f"KGE  = {stats['kge']:.3f}")
    print(f"PBIAS= {stats['pbias']:.1f}%  → {rating['pbias']}")

    results.append({
        "model": model,
        "station": name,
        "start": START,
        "end": END,
        "n_obs": len(obs),
        "n_sim": len(sim),
        "nse": stats["nse"],
        "r2": stats["r2"],
        "rmse": stats["rmse"],
        "pbias": stats["pbias"],
        "kge": stats["kge"],
        "nse_rating": rating["nse"],
        "pbias_rating": rating["pbias"],
        })

df_results = pd.DataFrame(results)
df_results.to_csv("streamflow_statistics.csv", index=False, float_format="%.4f")