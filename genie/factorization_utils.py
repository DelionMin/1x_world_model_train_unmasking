import torch
import torch.nn as nn
from einops import rearrange


class FactorizedEmbedding(nn.Module):
    """
    Each token's embedding is the sum of the embeddings in each factorized vocabulary.
    Equivalent to nn.Embedding when `num_factored_vocabs` = 1.
    """
    # <CR MIN> Embedding is learnable that each word-vector can indicate similarity to the others 

    def __init__(self, factored_vocab_size: int, num_factored_vocabs: int, d_model: int, mask_token_id: int):
        """
        Args:
            config: Should specify `factored_vocab_size`, `d_model`, `num_factored_vocabs`, `image_vocab_size`.
                E.g. genie.config.GenieConfig
        """
        super().__init__()

        # <CR MIN> Length of a vocab(embedding table)
        self.factored_vocab_size = factored_vocab_size
        # <CR MIN> The number of vocab(embedding table)
        self.num_factored_vocabs = num_factored_vocabs
        # <CR MIN> Dimension of a vector on vocab
        self.d_model = d_model
        # <CR MIN> Mask implementation
        self.mask_token_id = mask_token_id

        # <CR MIN> 
        # token_label = (i, j)         # i from vocab_0, j from vocab_1
        # embedding = factored_embeds[0](i) + factored_embeds[1](j)
        # factored_vocab_size: the number of discrete classes per factor (per embedding table)
        # num_factored_vocabs: the number of embedding tables
        
        # ***HERE COMES d_model***
        # nn.Embedding creates a look-up table of 'factored_vocab_size' rows and
        # 'd_model' columns. 
        # < CHECK > It was originally 'ParameterList' but replaced with ModuleList that this layer can be properly trained
        self.factored_embeds = nn.ModuleList([nn.Embedding(factored_vocab_size, d_model)
                                                 for _ in range(num_factored_vocabs)])
        # <CR MIN> Mask implementation with zeros of d_model long
        # <CR MIN> mask_token_embed = [1 d_model]
        # <CR MIN> Sets mask_token_embed to be learnable
        self.mask_token_embed = nn.Parameter(torch.zeros(1, d_model))

    def forward(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        """
        Args:
            input_ids: Shape (B, T, H*W)

        Returns:
            input embeddings: Shape (B, T, H*W, d_model)
        """
        # initialize all embeddings to the mask token embedding, and then fill in actual token embeddings
        # <CR MIN> input_ids.size() + (1,) = [B T N 1] / + (1,) is tuple concatenation 
        # <CR MIN> [1 d_model].repeat([B T N 1]) => [B T N*1 1*d_model] = [B T N d_model]
        embeds = self.mask_token_embed.repeat(input_ids.size() + (1,))

        # <CR MIN> [B T N] boolean tensor
        is_not_mask = input_ids != self.mask_token_id

        # <CR MIN> input_ids[is_not_mask] flattens the output
        # factored_token_ids = [N_t, num_factored_vocabs] // N_t stands for the number of 'True' entity in is_not_mask
        factored_token_ids = factorize_token_ids(
            input_ids[is_not_mask], self.num_factored_vocabs, self.factored_vocab_size
        )

        # <CR MIN> factored_token_ids.unbind(-1) returns [num_factored_vocabs N_t] 
        # each element of shape [N_t] are with token IDs for each vocabulary in ascending 'digit' order (least significant factor first)
        # Since 'factored_embeds' is also 'num_factored_vocabs' long, zip groups (each embedding table with token factors in the same digit)
        
        # returns 'A python list of [N_t d_model] tensors that is 'num_factored_vocabs' long, so you have to stack them 
        # to make [num_factored_vocabs N_t d_model]
        # And by summing up, you can finally get [N_t d_model] that includes all the token factors information in one vector in d_model

        unmasked_embeds = [
            factored_embed(factored_token_ids)
            for factored_embed, factored_token_ids in zip(self.factored_embeds, factored_token_ids.unbind(-1))
        ]

        # <CR MIN> Writes each 'N_t' embedding vectors back to the locations that 'is_not_mask' indicates
        embeds[is_not_mask] = torch.sum(torch.stack(unmasked_embeds), dim=0)
        return embeds

# <MIN> HARD-CODED to be in the size specified in config
def factorize_token_ids(
    token_ids: torch.LongTensor,
    num_factored_vocabs: int = 3,
    factored_vocab_size: int = 40
) -> torch.LongTensor:
    """
    `token_ids`: any size tensor with token id values in [0, image_vocab_size = 2**18).

    Returns:
        Size token_ids.size() + (num_factored_vocabs,), where the last dimension has token ids in
        each individual vocabulary, with values in [0, factored_vocab_size = 512)
    """
    # <CR MIN> powers = [1, 512]
    powers = factored_vocab_size ** torch.arange(num_factored_vocabs, device=token_ids.device)
    # <CR MIN> token_ids.unsqueeze(-1) adds a dimension for the last place ([2] -> [2, 1] // [1234, 5678] -> [[1234],[5678]])
    # token_ids.unsqueeze(-1) // powers
    # [[1234 // 1, 1234 // 512],   =>   [[1234, 2],   
    #  [5678 // 1, 5678 // 512]]        [5678, 11]]
    # (token_ids.unsqueeze(-1) // powers) % factored_vocab_size
    # [[1234, 2],    =>   [[210, 2],  
    #  [5678, 11]]         [46, 11]]
    return (token_ids.unsqueeze(-1) // powers) % factored_vocab_size

# <MIN> HARD-CODED to be in the size specified in config
def unfactorize_token_ids(
    factored_token_ids: torch.LongTensor,
    num_factored_vocabs: int = 3,
    factored_vocab_size: int = 40
) -> torch.LongTensor:
    """
    Inverse of `factorize_token_ids`.
    It is assumed that the last dimension of `factored_token_ids` is the vocabulary dimension.

    Returns:
        Size token_ids.size()[:-1], with values in [0, image_vocab_size = 2**18)
    """
    powers = factored_vocab_size ** torch.arange(num_factored_vocabs, device=factored_token_ids.device)
    return (factored_token_ids * powers).sum(dim=-1)

# <MIN> HARD-CODED to be in the size specified in config
def factorize_labels(
    labels_THW: torch.LongTensor,
    num_factored_vocabs: int = 3,
    factored_vocab_size: int = 40
) -> torch.LongTensor:
    """
    Simply `factorize_token_ids` followed by permuting dimensions.
    labels_THW: shape (B, T, H, W), values in [0, image_vocab_size=2**18)

    Returns:
        factored_labels: shape (B, num_factored_vocabs=2, T, H, W), values in [0, factored_vocab_size=512)
    """
    factored_labels = factorize_token_ids(labels_THW, num_factored_vocabs, factored_vocab_size)
    return rearrange(factored_labels, "b t h w num_factored_vocabs -> b num_factored_vocabs t h w")


def nth_root(x, n):
    root = round(x ** (1 / n))
    assert root ** n == x, (x, n, root)
    return root
