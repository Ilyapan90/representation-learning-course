"""knn_evaluate: k-nearest-neighbour classification on a representation, with two vote weightings."""

# =============================================================================
# SECTION 1: Imports
# What: torch and its functional module (for L2 normalisation).
# Why:  similarity and top-k run on the device; the votes run on the CPU.
# =============================================================================
import torch
import torch.nn.functional as F


# =============================================================================
# SECTION 2: Find the neighbours, vote, and score
# What: for every query, finds the k bank items with the highest cosine
#       similarity, then lets them vote for their classes twice:
#       "cosine": each neighbour adds its similarity s to its class;
#       "exp":    each neighbour adds exp(s / temperature).
#       Returns top-1 and top-5 accuracy (percent) of both votes, the five
#       highest-scoring classes per query, and the neighbours themselves.
# Why:  the assignment's k-NN uses cosine similarity on L2-normalised h,
#       k = 20 and a similarity-weighted vote, with no training. The exp vote
#       (Wu et al. 2018, used by DINO and solo-learn) comes from the same
#       neighbour search at no extra cost and is reported beside it.
# =============================================================================
def knn_evaluate(
    bank_features, bank_labels, query_features, query_labels, num_classes,
    k=20, temperature=0.07, device="cpu", chunk_size=1000,
) -> dict:
    # --- Step 1: normalise and place the bank ---------------------------------
    # What: L2-normalise both sets; put the bank on the device.
    # Why:  after normalisation a dot product is the cosine similarity.
    bank = F.normalize(bank_features.float(), dim=1).to(device)
    queries = F.normalize(query_features.float(), dim=1)
    bank_labels = torch.as_tensor(bank_labels).long().cpu()
    query_labels = torch.as_tensor(query_labels).long().cpu()

    # --- Step 2: the k most similar bank items, chunk by chunk -----------------
    # What: similarities of chunk_size queries against the whole bank, then
    #       the k largest, most similar first.
    # Why:  1,000 x 90,000 similarities are 360 MB; all 10,000 queries at once
    #       would be 3.6 GB.
    neighbor_similarity, neighbor_index = [], []
    for start in range(0, len(queries), chunk_size):
        similarity = queries[start : start + chunk_size].to(device) @ bank.T
        values, indices = similarity.topk(k, dim=1)
        neighbor_similarity.append(values.cpu())
        neighbor_index.append(indices.cpu())
    neighbor_similarity = torch.cat(neighbor_similarity)  # [Q, k]
    neighbor_index = torch.cat(neighbor_index)  # [Q, k]
    neighbor_labels = bank_labels[neighbor_index]  # [Q, k]

    # --- Step 3: the two votes and their scores ---------------------------------
    # What: sums each vote per class, takes the five best classes (fewer when
    #       there are fewer than five classes), and measures how often the true
    #       class is first (top-1) or among them (top-5).
    # Why:  a negative similarity is used as it is (the literal reading of a
    #       similarity-weighted vote).
    result = {}
    num_predicted = min(5, num_classes)
    for name, weights in (("cosine", neighbor_similarity), ("exp", torch.exp(neighbor_similarity / temperature))):
        scores = torch.zeros(len(queries), num_classes).scatter_add_(1, neighbor_labels, weights)
        predictions = scores.topk(num_predicted, dim=1).indices  # [Q, num_predicted]
        result[f"{name}_top1"] = (predictions[:, 0] == query_labels).float().mean().item() * 100
        result[f"{name}_top5"] = (predictions == query_labels[:, None]).any(dim=1).float().mean().item() * 100
        result[f"predictions_{name}"] = predictions
    result["neighbor_index"] = neighbor_index
    result["neighbor_similarity"] = neighbor_similarity
    return result
