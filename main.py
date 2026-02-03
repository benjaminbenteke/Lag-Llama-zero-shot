# Get Lag-llama
import os
import sys



current_dir = os.getcwd()          # gets current folder
sys.path.append(os.path.join(os.getcwd(), "lag-llama"))



import warnings

warnings.simplefilter("ignore", UserWarning)

from gluonts.torch import TemporalFusionTransformerEstimator, DeepAREstimator
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.evaluation import make_evaluation_predictions
from lag_llama.gluon.estimator import LagLlamaEstimator
from gluonts.dataset.pandas import PandasDataset
from tqdm.autonotebook import tqdm
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from itertools import islice
import pandas as pd
import torch


dataset = pd.read_csv('../rvdss-flua.csv', index_col=0, parse_dates=True)


dataset["date"] = pd.to_datetime(dataset["date"])
dataset = dataset.rename(columns={"virus.group": "virus_group"})
print(dataset["virus_group"].unique())
dataset= dataset[dataset['virus_group']=='FLUA']

# df_wide[df_wide["type"] == "positivity"]
dataset["type"] = dataset["type"].str.strip()
dataset = dataset[dataset["type"] == "positivity"]


dataset = dataset[["date", "v","prov"]]      # select only 'date' and 'v' columns

# Name: target
dataset = dataset.rename(columns={"v": "target"})
dataset = dataset.rename(columns={"prov": "item_id"})

dataset = dataset.sort_values(["item_id", "date"])

dataset.head()



import matplotlib.pyplot as plt


# Filter from August 2025
df_filtered = dataset[dataset['date'] >= '2025-08-24']

# Get regions
regions = df_filtered['item_id'].unique()
n_regions = len(regions)

# Determine subplot grid size
n_cols = 2  # adjust as you like
n_rows = (n_regions + n_cols - 1) // n_cols  # ceiling division

fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 3), sharex=False)
axes = axes.flatten()  # flatten in case of multiple rows

for i, region in enumerate(regions):
    gdf = df_filtered[df_filtered['item_id'] == region]
    axes[i].plot(gdf['date'], gdf['target'], marker='o', linestyle='-')
    axes[i].set_title(region)
    axes[i].set_xlabel("Date")
    axes[i].set_ylabel("Target")
    axes[i].grid(True)
    axes[i].tick_params(axis='x', rotation=45)

# Remove unused subplots if any
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("dt.png")
# plt.show()


# Pivot: item_id becomes columns
dataset = dataset.pivot(index='date', columns='item_id', values='target')

# Optional: reset column names (flatten MultiIndex if needed)
dataset.columns.name = None

print(dataset)



def preprocess_epiweekly(data):
    # Ensure index is datetime
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()

    # Compute epi week start date (Sunday)
    def epiweek_start(date):
        iso_year, iso_week, iso_weekday = date.isocalendar()
        return pd.to_datetime(f'{iso_year}-W{iso_week}-1', format='%G-W%V-%u')
    
    data['epi_start'] = data.index.map(epiweek_start)

    # Aggregate by epi week
    data_epi = data.groupby('epi_start').mean()

    # Fill missing epi weeks: To be discussed
    full_index = pd.date_range(start=data_epi.index.min(),
                               end=data_epi.index.max(),
                               freq='W-MON')
    data_epi = data_epi.reindex(full_index)

    # Convert numeric columns to float32
    for col in data_epi.columns:
        data_epi[col] = data_epi[col].astype('float32')

    # Create PandasDataset for Lag-LLaMA
    return PandasDataset(dict(data_epi), freq='W-SUN')


# backtrain_dataset = preprocess_epiweekly(train_data)
backtest_dataset  = preprocess_epiweekly(dataset)

# Convert back to DataFrame for inspection
test_df_check = pd.DataFrame(backtest_dataset)

def preprocess_dataset(data):
    for col in data.columns:
        if data[col].dtype != 'object' and not pd.api.types.is_string_dtype(data[col]):
            data[col] = data[col].astype('float32')
    return PandasDataset(dict(data))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
from gluonts.torch.distributions.studentT import StudentTOutput


def lag_llama_zero_shot(context_length, prediction_length, use_rope_scaling, batch_size, num_samples, backtest_dataset):
    
    ckpt = torch.load('./lag-llama.ckpt', map_location=device, weights_only=False)
    estimator_args = ckpt["hyper_parameters"]["model_kwargs"]

    rope_scaling_arguments = {
        "type": "linear",
        "factor": max(1.0, (context_length + prediction_length) / estimator_args["context_length"]),
    }

    estimator = LagLlamaEstimator(
        ckpt_path="lag-llama.ckpt",
        prediction_length=prediction_length,
        context_length=context_length,
        input_size=estimator_args["input_size"],
        n_layer=estimator_args["n_layer"],
        n_embd_per_head=estimator_args["n_embd_per_head"],
        n_head=estimator_args["n_head"],
        scaling=estimator_args["scaling"],
        time_feat=estimator_args["time_feat"],
        rope_scaling=rope_scaling_arguments if use_rope_scaling else None,
        batch_size=batch_size,
        num_parallel_samples=num_samples,
        lags_seq= ["Q", "M", "W", "D", "H", "min", "s"]
    )

    lightning_module = estimator.create_lightning_module()
    transformation = estimator.create_transformation()
    predictor = estimator.create_predictor(transformation, lightning_module)

    forecast_zero_shot_it, ts_zero_shot_it = make_evaluation_predictions(
        dataset=backtest_dataset,
        predictor=predictor,
        num_samples=num_samples
    )
    zero_shot_forecasts = list(forecast_zero_shot_it)
    zero_shot_tss = list(ts_zero_shot_it)

    evaluator = Evaluator()
    agg_metrics, ts_metrics = evaluator(iter(zero_shot_tss), iter(zero_shot_forecasts))

    return zero_shot_forecasts, zero_shot_tss, agg_metrics


def print_crps_zero_shot(context_length, use_rope_scaling, agg_metrics):
    crps = agg_metrics['mean_wQuantileLoss']
    print(f"Lag-Llama Zero-Shot ({context_length}) rope_scaled ({use_rope_scaling}) CRPS: {crps:.4f}")
    return crps


def print_crps_fine_tuning(context_length, lr, agg_metrics):
    crps = agg_metrics['mean_wQuantileLoss']
    print(f"Lag-Llama Fine-Tuning ({context_length}) Lr {lr} CRPS: {crps:.4f}")
    return crps


import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import islice

def plotting(forecasts, tss, context_length=32, prediction_length=4, type_= "zero-shot"):
    """
    Plot Lag-LLaMA forecasts vs actual series.
    
    Parameters
    ----------
    forecasts : list
        List of forecast objects from Lag-LLaMA
    tss : list
        List of pandas Series corresponding to actual time series
    prediction_length : int
        Number of future steps to plot (default 4)
    """
    
    plt.figure(figsize=(20, 25))
    plt.rcParams.update({'font.size': 14})
    date_formatter = mdates.DateFormatter('%Y-%m-%d')

    # Plot up to 9 series
    for idx, (forecast, ts) in islice(enumerate(zip(forecasts, tss)), 15):
        ax = plt.subplot(5, 3, idx + 1)
        
        # Plot last few points of actual series
        ts_tail = ts[-4 * prediction_length:]
#         print(ts_tail)
        ax.plot(ts_tail.index.to_timestamp(), ts_tail.values, 
                label="Target", color="black", marker='o')
        
        # Plot forecast
        forecast.plot(color='green')
        
        # Formatting
        ax.set_title(forecast.item_id, fontsize=14)
        ax.xaxis.set_major_formatter(date_formatter)
        plt.xticks(rotation=90)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(type_+"_{}".format(context_length)+".png", bbox_inches='tight')
    plt.show()
    
    
    
    
# forecasts_zero_shot_len_32_false, tss_zero_shot_len_32_false, agg_metrics = lag_llama_zero_shot(32, False)
prediction_length = 4
context_length= 32 # how many lags to use as context
num_samples= 30 # how many samples for each distribution
batch_size=64 # 
epoch=50 # No need as we are in zero-shot mode. 

context_length = 32

forecasts_zero_shot_len_32_false, tss_zero_shot_len_32_false, agg_metrics = lag_llama_zero_shot(
    context_length=context_length,
    prediction_length=prediction_length,
    use_rope_scaling=False,
    batch_size=batch_size,
    num_samples=num_samples,
    backtest_dataset=backtest_dataset
)
zero_shot_len_32_false = print_crps_zero_shot(context_length, False, agg_metrics)

plotting(forecasts_zero_shot_len_32_false, tss_zero_shot_len_32_false, context_length=context_length, prediction_length=prediction_length)




