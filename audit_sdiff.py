"""Re-evaluate both S-Diff variants with three paired seeds."""
from verify import audit, MOVIES, GROCERY
from summarize import summarize
from baselines import check_data

if __name__ == '__main__':
    check_data()
    for dataset in (MOVIES, GROCERY):
        for seed in range(3):
            audit(dataset,seed,['spectral','uniform'],reverse=(seed==0))
    summarize([0,1,2])

