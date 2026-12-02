import argparse

def str2bool(v):
    return str(v).lower() in ("true", "1", "yes")

def casp_version_type(value):
    if str(value).lower() == "debug":
        return "debug"
    try:
        version = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "CASP version must be an integer from 7 to 12, or 'debug'."
        ) from exc
    if version < 7 or version > 12:
        raise argparse.ArgumentTypeError("CASP version must be between 7 and 12.")
    return version

def get_parameters():

    parser = argparse.ArgumentParser(
        description="Train or visualize an attention model for protein angle prediction."
    )

    # Model Hyper-parameters
    parser.add_argument('--d_in', dest='d_in', default=49, type=int,
                        help="Model input dimension.")
    parser.add_argument('--d_hidden', dest='d_hidden', default=512, type=int,
                        help="Dimensionality of RNN hidden state.")
    parser.add_argument('--dim', dest='dim', default=256, type=int,
                        help="Attention Layer Dim.")
    parser.add_argument('--d_embedding', dest='d_embedding', default=32, type=int,
                        help="Embedding dimension.")
    parser.add_argument('--n_heads', dest='n_heads', default=8, type=int,
                        help="Number of heads in Attention Layer.")
    parser.add_argument('--head_dim', dest='head_dim', default=64, type=int,
                        help="Dimension of heads in Attention Layer.")
    parser.add_argument('-int_seq','--integer_sequence', dest='integer_sequence', type=str2bool, default=False,
                        help="Use integer amino-acid sequences instead of PSSM features. "
                             "Overridden to match --mode when the two disagree.")

    # Training parameters
    parser.add_argument('-lr', '--learning_rate', dest='learning_rate', default=0.001, type=float,
                        help="Learning Rate.")
    parser.add_argument('-e', '--epoch', type=int, default=10, help="Training Epochs.")
    parser.add_argument('-b', '--batch', dest='batch',type=int, default=4,
                        help="Batch size during each training step.")
    parser.add_argument('-t','--train', type=str2bool, default=False,help="True when train the model, \
                        else used for testing.")
    parser.add_argument('--mode', type=str, default='pssms', choices=['pssms', 'seqs'],
                        help="Model input. 'pssms' uses sequence, PSSM, and secondary structure. "
                             "'seqs' uses the integer amino-acid sequence only.")
    parser.add_argument('--max_steps', type=int, default=0,
                        help="Stop training after this many batches. 0 trains every batch.")
    # Validation
    parser.add_argument('--idx', type=int, default=0,
                        help="Protein index inside the first batch to write as PDB files.")

    # Data
    parser.add_argument('--casp_version', type=casp_version_type, default='debug',
                        help="SidechainNet CASP version (7-12) or 'debug' for the small dataset.")
    parser.add_argument('--thinning', type=int, default=30,
                        help="SidechainNet training-set thinning. Ignored for the debug dataset.")
    parser.add_argument('--num_workers', type=int, default=0,
                        help="DataLoader workers. Keep at 0 on Windows.")

    # Base Directory
    parser.add_argument('-m', '--model_save_path', type=str, default='./models',
                        help="Path to Saved model directory.")
    parser.add_argument('--plot_dir', type=str, default='./plots',
                        help="Directory for predicted and reference PDB/HTML files.")
    return parser.parse_args()
    
