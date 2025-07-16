import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Paste the JSON data here
# CORRECTED: All non-standard whitespace has been removed.
json_data_string = """
{
  "analysis_config": {
    "datasets": [
      "fiqa",
      "scidocs",
      "scifact",
      "nq",
      "fever",
      "hotpotqa",
      "trec-covid"
    ],
    "initial_k": 100,
    "final_k": 50,
    "max_queries": 100,
    "successful_datasets": [
      "fiqa",
      "scidocs",
      "scifact",
      "nq",
      "fever",
      "hotpotqa",
      "trec-covid"
    ],
    "failed_datasets": []
  },
  "per_dataset_results": {
    "fiqa": {
      "dataset_name": "fiqa",
      "analysis_config": {
        "initial_k": 100,
        "final_k": 50,
        "max_queries": 100,
        "total_queries_analyzed": 100
      },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.2930797188703797,
            "NDCG@50": 0.30575697135266017,
            "Precision@50": 0.0218,
            "Recall@50": 0.46242063492063484
          },
          "semantic": {
            "MRR@50": 0.3462135840797926,
            "NDCG@50": 0.35105292263955495,
            "Precision@50": 0.027200000000000005,
            "Recall@50": 0.5513412698412699
          },
          "rrf": {
            "MRR@50": 0.35694661469609096,
            "NDCG@50": 0.376985815191357,
            "Precision@50": 0.028200000000000003,
            "Recall@50": 0.5651825396825396
          },
          "ce_score_fusion": {
            "MRR@50": 0.4224542421767841,
            "NDCG@50": 0.4249478311146392,
            "Precision@50": 0.03,
            "Recall@50": 0.602031746031746
          },
          "bm25_reranked": {
            "MRR@50": 0.37665050283618057,
            "NDCG@50": 0.36416599108628667,
            "Precision@50": 0.0218,
            "Recall@50": 0.46242063492063484
          },
          "semantic_reranked": {
            "MRR@50": 0.438222090766131,
            "NDCG@50": 0.4233670879588503,
            "Precision@50": 0.027200000000000005,
            "Recall@50": 0.5513412698412699
          },
          "rrf_reranked": {
            "MRR@50": 0.42623373453396335,
            "NDCG@50": 0.4165920802633021,
            "Precision@50": 0.028200000000000003,
            "Recall@50": 0.5651825396825396
          },
          "overlap_ce": {
            "MRR@50": 0.20236805028476856,
            "NDCG@50": 0.2629180526018226,
            "Precision@50": 0.0302,
            "Recall@50": 0.6068492063492064
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 60.399016463083164 },
          "semantic": { "queries_per_second": 6.6294084247667815 },
          "rrf": { "queries_per_second": 19.248311099183386 },
          "ce_score_fusion": { "queries_per_second": 1.640973957392934 },
          "bm25_reranked": { "queries_per_second": 6.609608583837832 },
          "semantic_reranked": { "queries_per_second": 5.593705161247336 },
          "rrf_reranked": { "queries_per_second": 4.985603893785854 },
          "overlap_ce": { "queries_per_second": 0.9594951157666366 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 39.14731788035178 }
      }
    },
    "scidocs": {
      "dataset_name": "scidocs",
      "analysis_config": { "total_queries_analyzed": 100 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.2710818345583923, "NDCG@50": 0.2104021216997578, "Precision@50": 0.0288, "Recall@50": 0.04809195402298849
          },
          "semantic": {
            "MRR@50": 0.34604071867126024, "NDCG@50": 0.2572108173966706, "Precision@50": 0.036000000000000004, "Recall@50": 0.060103448275862066
          },
          "rrf": {
            "MRR@50": 0.3493244616577417, "NDCG@50": 0.25853263067060495, "Precision@50": 0.035, "Recall@50": 0.058425287356321826
          },
          "ce_score_fusion": {
            "MRR@50": 0.2951366348466696, "NDCG@50": 0.22784706099714405, "Precision@50": 0.033, "Recall@50": 0.05509195402298849
          },
          "bm25_reranked": {
            "MRR@50": 0.2929284406168571, "NDCG@50": 0.21241033693548028, "Precision@50": 0.0288, "Recall@50": 0.04809195402298849
          },
          "semantic_reranked": {
            "MRR@50": 0.3100704417329689, "NDCG@50": 0.24525583163816403, "Precision@50": 0.036000000000000004, "Recall@50": 0.060103448275862066
          },
          "rrf_reranked": {
            "MRR@50": 0.3001736299115717, "NDCG@50": 0.23558783843254624, "Precision@50": 0.035, "Recall@50": 0.058425287356321826
          },
          "overlap_ce": {
            "MRR@50": 0.15852795558781121, "NDCG@50": 0.16985686452230464, "Precision@50": 0.0356, "Recall@50": 0.05943678160919539
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 66.13109721102774 },
          "semantic": { "queries_per_second": 27.97844441785106 },
          "rrf": { "queries_per_second": 19.849434448065995 },
          "ce_score_fusion": { "queries_per_second": 1.7198433356782166 },
          "bm25_reranked": { "queries_per_second": 6.808596293057821 },
          "semantic_reranked": { "queries_per_second": 5.967946482128484 },
          "rrf_reranked": { "queries_per_second": 5.527900702270594 },
          "overlap_ce": { "queries_per_second": 1.0600678456927664 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 47.84825005333574 }
      }
    },
    "scifact": {
      "dataset_name": "scifact",
      "analysis_config": { "total_queries_analyzed": 100 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.6505877368740726, "NDCG@50": 0.7282872002889097, "Precision@50": 0.019799999999999998, "Recall@50": 0.9216666666666667
          },
          "semantic": {
            "MRR@50": 0.7103874269005847, "NDCG@50": 0.7930956503473193, "Precision@50": 0.0204, "Recall@50": 0.94
          },
          "rrf": {
            "MRR@50": 0.7308429932988756, "NDCG@50": 0.8115748402630204, "Precision@50": 0.021199999999999997, "Recall@50": 0.98
          },
          "ce_score_fusion": {
            "MRR@50": 0.7037678580504412, "NDCG@50": 0.7758222081237278, "Precision@50": 0.0206, "Recall@50": 0.955
          },
          "bm25_reranked": {
            "MRR@50": 0.6946713374344954, "NDCG@50": 0.7614417715775131, "Precision@50": 0.019799999999999998, "Recall@50": 0.9216666666666667
          },
          "semantic_reranked": {
            "MRR@50": 0.7179759744817794, "NDCG@50": 0.7894039149949763, "Precision@50": 0.0204, "Recall@50": 0.94
          },
          "rrf_reranked": {
            "MRR@50": 0.7084309483982659, "NDCG@50": 0.789575691063654, "Precision@50": 0.021199999999999997, "Recall@50": 0.98
          },
          "overlap_ce": {
            "MRR@50": 0.16459839231026996, "NDCG@50": 0.3311667357547873, "Precision@50": 0.0212, "Recall@50": 0.98
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 88.54709270339549 },
          "semantic": { "queries_per_second": 29.154402871577002 },
          "rrf": { "queries_per_second": 22.067800903093758 },
          "ce_score_fusion": { "queries_per_second": 1.4139108025901628 },
          "bm25_reranked": { "queries_per_second": 5.666781768487644 },
          "semantic_reranked": { "queries_per_second": 4.971651255052412 },
          "rrf_reranked": { "queries_per_second": 4.68492844664662 },
          "overlap_ce": { "queries_per_second": 0.9008845228620446 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 47.73334441284782 }
      }
    },
    "nq": {
      "dataset_name": "nq",
      "analysis_config": { "total_queries_analyzed": 100 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.2974938318328332, "NDCG@50": 0.3928990932499905, "Precision@50": 0.0176, "Recall@50": 0.74
          },
          "semantic": {
            "MRR@50": 0.4096680832239656, "NDCG@50": 0.5034143523922165, "Precision@50": 0.0204, "Recall@50": 0.86
          },
          "rrf": {
            "MRR@50": 0.41648739846923877, "NDCG@50": 0.5190189269448723, "Precision@50": 0.0212, "Recall@50": 0.9
          },
          "ce_score_fusion": {
            "MRR@50": 0.6107041356398741, "NDCG@50": 0.6706813833210549, "Precision@50": 0.0216, "Recall@50": 0.92
          },
          "bm25_reranked": {
            "MRR@50": 0.5807896825396826, "NDCG@50": 0.611372572616919, "Precision@50": 0.0176, "Recall@50": 0.74
          },
          "semantic_reranked": {
            "MRR@50": 0.591774642024642, "NDCG@50": 0.6394734668769213, "Precision@50": 0.0204, "Recall@50": 0.86
          },
          "rrf_reranked": {
            "MRR@50": 0.6170292207792207, "NDCG@50": 0.6742725130083681, "Precision@50": 0.0212, "Recall@50": 0.9
          },
          "overlap_ce": {
            "MRR@50": 0.18146942661517643, "NDCG@50": 0.32306865295548165, "Precision@50": 0.0212, "Recall@50": 0.9
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 15.829450448787494 },
          "semantic": { "queries_per_second": 26.195279083474006 },
          "rrf": { "queries_per_second": 9.878630483917712 },
          "ce_score_fusion": { "queries_per_second": 2.164735463287243 },
          "bm25_reranked": { "queries_per_second": 6.774152978520822 },
          "semantic_reranked": { "queries_per_second": 7.5999766617537965 },
          "rrf_reranked": { "queries_per_second": 5.304040023605694 },
          "overlap_ce": { "queries_per_second": 1.3374163772781584 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 52.91593116283027 }
      }
    },
    "fever": {
      "dataset_name": "fever",
      "analysis_config": { "total_queries_analyzed": 100 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.6872527472527472, "NDCG@50": 0.7546569652728027, "Precision@50": 0.019999999999999997, "Recall@50": 0.91125
          },
          "semantic": {
            "MRR@50": 0.7575782085561497, "NDCG@50": 0.8045842204523393, "Precision@50": 0.0204, "Recall@50": 0.9210119047619049
          },
          "rrf": {
            "MRR@50": 0.7818106758832565, "NDCG@50": 0.8381890635401422, "Precision@50": 0.020599999999999997, "Recall@50": 0.9310119047619048
          },
          "ce_score_fusion": {
            "MRR@50": 0.8151543290043289, "NDCG@50": 0.8538274501569901, "Precision@50": 0.0212, "Recall@50": 0.9510119047619048
          },
          "bm25_reranked": {
            "MRR@50": 0.8112424242424242, "NDCG@50": 0.8458492539545353, "Precision@50": 0.019999999999999997, "Recall@50": 0.91125
          },
          "semantic_reranked": {
            "MRR@50": 0.8285833333333333, "NDCG@50": 0.8618671875918408, "Precision@50": 0.0204, "Recall@50": 0.9210119047619049
          },
          "rrf_reranked": {
            "MRR@50": 0.8188376623376624, "NDCG@50": 0.8567850770910715, "Precision@50": 0.020599999999999997, "Recall@50": 0.9310119047619048
          },
          "overlap_ce": {
            "MRR@50": 0.20327580442712598, "NDCG@50": 0.3604659236413808, "Precision@50": 0.0212, "Recall@50": 0.9510119047619048
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 9.294861453222712 },
          "semantic": { "queries_per_second": 22.782660642645 },
          "rrf": { "queries_per_second": 5.461776533741644 },
          "ce_score_fusion": { "queries_per_second": 1.5772030017766088 },
          "bm25_reranked": { "queries_per_second": 4.466831129417946 },
          "semantic_reranked": { "queries_per_second": 6.006202407983242 },
          "rrf_reranked": { "queries_per_second": 3.6351288820226086 },
          "overlap_ce": { "queries_per_second": 0.9072021290097082 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 45.26903999579824 }
      }
    },
    "hotpotqa": {
      "dataset_name": "hotpotqa",
      "analysis_config": { "total_queries_analyzed": 100 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.7998825063825064, "NDCG@50": 0.6280830794336967, "Precision@50": 0.027200000000000002, "Recall@50": 0.68
          },
          "semantic": {
            "MRR@50": 0.75150839743332, "NDCG@50": 0.5771446759639147, "Precision@50": 0.026799999999999997, "Recall@50": 0.67
          },
          "rrf": {
            "MRR@50": 0.7974897068511199, "NDCG@50": 0.6457971533293051, "Precision@50": 0.029200000000000004, "Recall@50": 0.73
          },
          "ce_score_fusion": {
            "MRR@50": 0.8947186147186147, "NDCG@50": 0.7353807035833277, "Precision@50": 0.031599999999999996, "Recall@50": 0.79
          },
          "bm25_reranked": {
            "MRR@50": 0.8771428571428571, "NDCG@50": 0.6817714592797199, "Precision@50": 0.027200000000000002, "Recall@50": 0.68
          },
          "semantic_reranked": {
            "MRR@50": 0.8743452380952381, "NDCG@50": 0.6761357171754256, "Precision@50": 0.026799999999999997, "Recall@50": 0.67
          },
          "rrf_reranked": {
            "MRR@50": 0.910352564102564, "NDCG@50": 0.724274623808256, "Precision@50": 0.029200000000000004, "Recall@50": 0.73
          },
          "overlap_ce": {
            "MRR@50": 0.44131663763889933, "NDCG@50": 0.4710288731208763, "Precision@50": 0.031799999999999995, "Recall@50": 0.795
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 6.75602834375325 },
          "semantic": { "queries_per_second": 21.180590431056395 },
          "rrf": { "queries_per_second": 5.0889551373052 },
          "ce_score_fusion": { "queries_per_second": 2.149222304883795 },
          "bm25_reranked": { "queries_per_second": 4.814519943759371 },
          "semantic_reranked": { "queries_per_second": 9.25406214285555 },
          "rrf_reranked": { "queries_per_second": 3.849233920768226 },
          "overlap_ce": { "queries_per_second": 1.1789874509114793 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 48.74431992104896 }
      }
    },
    "trec-covid": {
      "dataset_name": "trec-covid",
      "analysis_config": { "total_queries_analyzed": 50 },
      "aggregate_statistics": {
        "method_performance": {
          "bm25": {
            "MRR@50": 0.8993571428571429, "NDCG@50": 0.4569925380971702, "Precision@50": 0.65, "Recall@50": 0.026998991922407983
          },
          "semantic": {
            "MRR@50": 0.9019999999999999, "NDCG@50": 0.5359417336150938, "Precision@50": 0.6584, "Recall@50": 0.028101797490693164
          },
          "rrf": {
            "MRR@50": 0.9466666666666665, "NDCG@50": 0.5379809806085487, "Precision@50": 0.6864, "Recall@50": 0.02879771333500066
          },
          "ce_score_fusion": {
            "MRR@50": 1.0, "NDCG@50": 0.6546471511517441, "Precision@50": 0.8388000000000001, "Recall@50": 0.03459387112840776
          },
          "bm25_reranked": {
            "MRR@50": 0.9733333333333333, "NDCG@50": 0.49808108156885417, "Precision@50": 0.65, "Recall@50": 0.026998991922407983
          },
          "semantic_reranked": {
            "MRR@50": 0.99, "NDCG@50": 0.5667089438355186, "Precision@50": 0.6584, "Recall@50": 0.028101797490693164
          },
          "rrf_reranked": {
            "MRR@50": 0.9866666666666666, "NDCG@50": 0.5571213929720107, "Precision@50": 0.6864, "Recall@50": 0.02879771333500066
          },
          "overlap_ce": {
            "MRR@50": 0.9083333333333333, "NDCG@50": 0.6464490457171829, "Precision@50": 0.8439999999999999, "Recall@50": 0.03484733716576958
          }
        },
        "timing_analysis": {
          "bm25": { "queries_per_second": 31.278307090742125 },
          "semantic": { "queries_per_second": 26.894718719201396 },
          "rrf": { "queries_per_second": 14.484687438334893 },
          "ce_score_fusion": { "queries_per_second": 1.5257507248063849 },
          "bm25_reranked": { "queries_per_second": 5.610396003183542 },
          "semantic_reranked": { "queries_per_second": 5.723264182282332 },
          "rrf_reranked": { "queries_per_second": 4.720306545145627 },
          "overlap_ce": { "queries_per_second": 0.8985930552369551 }
        },
        "consensus_analysis": { "mean_consensus_percentage": 35.66167053517876 }
      }
    }
  }
}
"""

def analyze_and_plot_metrics():
    """
    Parses the JSON data, creates a pandas DataFrame, and generates
    visualizations for performance metrics and timing analysis.
    """
    # Load the JSON data
    data = json.loads(json_data_string)
    
    # --- 1. Data Preparation ---
    # Extract the relevant data points into a list of dictionaries
    records = []
    for dataset_name, dataset_data in data['per_dataset_results'].items():
        stats = dataset_data['aggregate_statistics']
        consensus = stats['consensus_analysis']['mean_consensus_percentage']
        
        for method_name, perf_data in stats['method_performance'].items():
            record = {
                'dataset': dataset_name,
                'method': method_name,
                'MRR@50': perf_data.get('MRR@50', 0),
                'NDCG@50': perf_data.get('NDCG@50', 0),
                'Precision@50': perf_data.get('Precision@50', 0),
                'Recall@50': perf_data.get('Recall@50', 0),
                'QPS': stats['timing_analysis'][method_name]['queries_per_second'],
                'Consensus': consensus
            }
            records.append(record)

    # Create a pandas DataFrame
    df = pd.DataFrame(records)

    # --- 2. Plotting ---
    sns.set_style("whitegrid")
    palette = "viridis"
    
    datasets = df['dataset'].unique()
    metrics_to_plot = ['MRR@50', 'NDCG@50', 'Precision@50', 'Recall@50', 'QPS']

    # Generate one figure per dataset
    for dataset in datasets:
        df_dataset = df[df['dataset'] == dataset].sort_values(by='MRR@50', ascending=False)
        
        fig, axes = plt.subplots(3, 2, figsize=(16, 20))
        fig.suptitle(f'Performance and Speed Metrics for Dataset: {dataset.upper()}', fontsize=20, y=1.02)
        
        # Flatten the axes array for easier iteration
        ax_flat = axes.flatten()

        for i, metric in enumerate(metrics_to_plot):
            ax = ax_flat[i]
            sns.barplot(x='method', y=metric, data=df_dataset, ax=ax, palette=palette)
            ax.set_title(f'{metric} Comparison', fontsize=14)
            ax.set_xlabel('Method', fontsize=12)
            ax.set_ylabel(metric, fontsize=12)
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            
            # Add value labels on top of bars
            for p in ax.patches:
                ax.annotate(f'{p.get_height():.2f}', 
                            (p.get_x() + p.get_width() / 2., p.get_height()), 
                            ha='center', va='center', 
                            xytext=(0, 9), 
                            textcoords='offset points',
                            fontsize=9)
        
        # Hide the unused subplot if there is one
        if len(metrics_to_plot) < len(ax_flat):
            ax_flat[-1].set_visible(False)

        plt.tight_layout()
        plt.savefig(f"{dataset}_metrics_comparison.png", bbox_inches='tight')
        plt.show()

    # --- 3. Plotting Average Consensus ---
    consensus_df = df[['dataset', 'Consensus']].drop_duplicates().sort_values(by='Consensus', ascending=False)
    
    plt.figure(figsize=(12, 7))
    ax_consensus = sns.barplot(x='dataset', y='Consensus', data=consensus_df, palette='plasma')
    ax_consensus.set_title('Mean Consensus Percentage per Dataset', fontsize=16)
    ax_consensus.set_xlabel('Dataset', fontsize=12)
    ax_consensus.set_ylabel('Mean Consensus (%)', fontsize=12)
    ax_consensus.tick_params(axis='x', rotation=45, labelsize=10)
    
    # Add value labels for the consensus plot
    for p in ax_consensus.patches:
        ax_consensus.annotate(f'{p.get_height():.2f}%', 
                              (p.get_x() + p.get_width() / 2., p.get_height()), 
                              ha='center', va='center', 
                              xytext=(0, 9), 
                              textcoords='offset points',
                              fontsize=10)

    plt.tight_layout()
    plt.savefig("average_consensus_comparison.png", bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    analyze_and_plot_metrics()