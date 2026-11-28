# Run this file with %run -i in the existing notebook, AFTER dataset construction.
from pathlib import Path
import numpy as np

out = Path(PROCESSED_DIR) / 'deep_training_inputs.npz'
assert len(target_df)==111302
assert np.isfinite(history_bank).all(), 'Fix season_boundary before exporting.'
assert len(static_cols)==63
assert np.array_equal(target_seq_indices[:,-1],target_indices-1)
np.savez_compressed(out,
    history=history_bank.astype(np.float32),
    static=static_bank.astype(np.float32),
    inclusive=inclusive_sequence_indices.astype(np.int32),
    target_last=target_seq_indices[:,-1].astype(np.int32),
    own=own_candidate_indices.astype(np.int32),
    opp=opp_candidate_indices.astype(np.int32),
    own_recency=own_recency.astype(np.float32),
    opp_recency=opp_recency.astype(np.float32),
    dates=target_dates.astype('datetime64[D]').astype(np.int64),
    history_dates=all_history_dates.astype('datetime64[D]').astype(np.int64),
    seasons=target_df.season.astype(str).to_numpy(dtype='U7'),
    games=target_df.game_id.astype(str).to_numpy(dtype='U32'),
    players=target_df.player_id.to_numpy(dtype=np.int64),
    y=labels.astype(np.float32), ema=ema_baseline.astype(np.float32),
    rotation=rotation_eligible.astype(bool),
    seq_cols=np.asarray(seq_cols,dtype='U64'), static_cols=np.asarray(static_cols,dtype='U64'))
print('Exported:',out.resolve())
