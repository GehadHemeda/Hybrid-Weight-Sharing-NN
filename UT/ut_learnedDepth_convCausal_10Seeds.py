
# ut_learnedDepth_convCausal_isCausalAttn_mask_torch201.py
# Torch 2.0.1 CPU–compatible: explicit attn_mask WITHOUT dtype/device kwargs.
# Learned depth + CAUSAL temporal convs + ACT + ponder cost.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

seed = 123
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
np.random.seed(seed); random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class PositionalEncoding(nn.Module):
    def __init__(self, hidden_size, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, hidden_size)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * -(np.log(10000.0) / hidden_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)

class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, n_heads=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.self_attn = nn.MultiheadAttention(
            hidden_size, n_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        normed = self.norm1(x)
        T = normed.size(1)
        # Torch 2.0.1 signature: generate_square_subsequent_mask(sz) only.
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(T)
        # Then move/cast to match the query tensor.
        #attn_mask = attn_mask.to(device=normed.device, dtype=normed.dtype)
        attn_mask = attn_mask.to(device=normed.device, dtype=torch.bool)

        attn_out = self.self_attn(
            normed, normed, normed,
            attn_mask=attn_mask,
            need_weights=False
        )[0]
        x = x + self.dropout(attn_out)
        normed = self.norm2(x)
        x = x + self.dropout(self.ffn(normed))
        return x

class TransitionFunctionCausalConv(nn.Module):
    def __init__(self, hidden_size, dropout=0.1, kernel_size=3):
        super().__init__()
        assert kernel_size >= 1 and kernel_size % 2 == 1
        self.kernel_size = kernel_size
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.depth_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size, padding=0, groups=hidden_size)
        self.point_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        x = x.transpose(1, 2)
        left_pad = self.kernel_size - 1
        if left_pad > 0:
            x = F.pad(x, (left_pad, 0))
        x = self.depth_conv(x)
        x = self.activation(x)
        x = self.point_conv(x)
        x = x.transpose(1, 2)
        x = self.dropout(x)
        return residual + 0.1 * x

class ACTModule(nn.Module):
    def __init__(self, hidden_size, epsilon=0.01, max_steps=8, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.epsilon = epsilon
        self.max_steps = max_steps
        self.halting_network = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        self.step = 0
        self.last_ponder = None

    def forward(self, x, step_fn):
        B, T, _ = x.size()
        device = x.device
        halting_prob = torch.zeros(B, T, 1, device=device)
        remainders   = torch.zeros(B, T, 1, device=device)
        n_updates    = torch.zeros(B, T, 1, device=device)
        previous_state = torch.zeros_like(x)

        threshold = 1.0 - self.epsilon
        state = x
        for step in range(self.max_steps):
            p = self.halting_network(state).view(B, T, 1)
            still_running = (halting_prob < threshold).float()

            new_halted = (halting_prob + p * still_running > threshold).float() * still_running
            still_running = (halting_prob + p * still_running <= threshold).float() * still_running

            if step == self.max_steps - 1:
                new_halted = torch.maximum(new_halted, still_running)
                still_running = torch.zeros_like(still_running)

            prev_h = halting_prob.clone()
            update_weights = p * still_running + new_halted * (1 - prev_h)

            self.step = step
            transformed = step_fn(state)

            halting_prob = prev_h + update_weights
            remainders   = remainders + new_halted * (1 - prev_h)
            n_updates    = n_updates + still_running + new_halted

            previous_state = previous_state + update_weights * transformed
            state = transformed

            if not bool(still_running.any().item()):
                break

        final_state = previous_state
        self.last_ponder = (n_updates + remainders).mean()
        return final_state

class UniversalTransformer(nn.Module):
    def __init__(self, window_size, input_dim, hidden_size, n_heads=4, act_eps=0.01, max_steps=8, dropout=0.1):
        super().__init__()
        self.window_size = window_size
        self.hidden_size = hidden_size
        self.input_dim = input_dim
        self.input_proj = nn.Linear(input_dim, hidden_size)
        self.pos_enc = PositionalEncoding(hidden_size, max_len=500)
        self.time_embeddings = nn.Parameter(torch.randn(max_steps, hidden_size))  # learned depth signal
        self.block = TransformerBlock(hidden_size, n_heads, dropout)
        self.transition = TransitionFunctionCausalConv(hidden_size, dropout, kernel_size=3)
        self.act = ACTModule(hidden_size, epsilon=act_eps, max_steps=max_steps, dropout=dropout)
        self.output_proj = nn.Linear(hidden_size, 1)
        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.time_embeddings, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        B, T, _ = x.size()
        x = self.input_proj(x)
        x = self.pos_enc(x)

        def step_fn(state):
            step = min(self.act.step, self.time_embeddings.size(0) - 1)
            time_emb = self.time_embeddings[step].unsqueeze(0).unsqueeze(0).expand(B, T, -1)
            state = state + time_emb
            state = self.block(state)       # masked self-attn + FFN
            state = self.transition(state)  # CAUSAL conv transition
            return state

        act_out = self.act(x, step_fn)
        last = act_out[:, -1, :]
        out = self.output_proj(last)
        return out

def run_r_interface_model(x_train, y_train, x_test, y_test,
                          window_size=30,
                          hidden_size=64,
                          n_heads=4,
                          max_steps=8,
                          act_eps=0.01,
                          dropout=0.1,
                          epochs=30,
                          batch_size=64,
                          learning_rate=1e-3, #1e-4,no and le-2 no
                          lambda_ponder=1e-3,
                          device_str='cpu'):
    input_dim = x_train.shape[-1]

    seed = 123
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

    device = torch.device(device_str)

    x_train = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train.squeeze(), dtype=torch.float32, device=device)
    x_test  = torch.tensor(x_test,  dtype=torch.float32, device=device)
    y_test  = torch.tensor(y_test.squeeze(),  dtype=torch.float32, device=device)

    train_ds = torch.utils.data.TensorDataset(x_train, y_train)
    g = torch.Generator(device=device).manual_seed(seed)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    model = UniversalTransformer(
        window_size=window_size,
        input_dim=input_dim,
        hidden_size=hidden_size,
        n_heads=n_heads,
        act_eps=act_eps,
        max_steps=max_steps,
        dropout=dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_dl:
            optimizer.zero_grad()
            pred = model(xb).view(-1) #model(xb).squeeze()===instead
            yb = yb.view(-1) #======new
            loss = criterion(pred, yb)
            if lambda_ponder > 0.0 and model.act.last_ponder is not None:
                loss = loss + lambda_ponder * model.act.last_ponder
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {total / len(train_dl):.6f}")

    model.eval()
    with torch.no_grad():
        #train_pred = model(x_train).squeeze().cpu().numpy()
        #test_pred  = model(x_test).squeeze().cpu().numpy()
        train_pred = model(x_train).view(-1).cpu().numpy() #====new
        test_pred = model(x_test).view(-1).cpu().numpy()   #====new
    return train_pred, test_pred

def get_ut_num_params(window_size=30,
                      input_dim=3,
                      hidden_size=64,
                      n_heads=4,
                      max_steps=8,
                      act_eps=0.01,
                      dropout=0.1,
                      device_str='cpu'):
    model = UniversalTransformer(
        window_size=window_size,
        input_dim=input_dim,
        hidden_size=hidden_size,
        n_heads=n_heads,
        act_eps=act_eps,
        max_steps=max_steps,
        dropout=dropout
    ).to(torch.device(device_str))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params)
    }

# ============================================================
# >>> NEW: SEED-AWARE WRAPPER FOR 10-SEED GRID SEARCH <<<
# The original run_r_interface_model() above is preserved unchanged.
# This new function receives the Seed explicitly from R.
# ============================================================
def run_r_interface_model_seeded(
        x_train,
        y_train,
        x_test,
        y_test,
        window_size=30,
        hidden_size=64,
        n_heads=4,
        max_steps=8,
        act_eps=0.01,
        dropout=0.1,
        epochs=30,
        batch_size=64,
        learning_rate=1e-3,
        lambda_ponder=1e-3,
        device_str='cpu',
        seed_value=123):

    # >>> NEW: convert and apply the current independent Seed.
    seed = int(seed_value)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # # >>> NEW: request deterministic PyTorch operations where available.
    # try:
    #     torch.use_deterministic_algorithms(True, warn_only=True)
    # except TypeError:
    #     # Compatibility fallback for PyTorch builds without warn_only.
    #     try:
    #         torch.use_deterministic_algorithms(True)
    #     except Exception:
    #         pass

    device = torch.device(device_str)
    input_dim = x_train.shape[-1]

    x_train = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train.squeeze(), dtype=torch.float32, device=device)
    x_test = torch.tensor(x_test, dtype=torch.float32, device=device)
    y_test = torch.tensor(y_test.squeeze(), dtype=torch.float32, device=device)

    train_ds = torch.utils.data.TensorDataset(x_train, y_train)

    # >>> NEW: Seed the DataLoader shuffle independently for this run.
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dl = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    # >>> NEW: a completely new UT model is created after setting the Seed.
    model = UniversalTransformer(
        window_size=window_size,
        input_dim=input_dim,
        hidden_size=hidden_size,
        n_heads=n_heads,
        act_eps=act_eps,
        max_steps=max_steps,
        dropout=dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0

        for xb, yb in train_dl:
            optimizer.zero_grad()

            pred = model(xb).view(-1)
            yb = yb.view(-1)

            loss = criterion(pred, yb)

            if lambda_ponder > 0.0 and model.act.last_ponder is not None:
                loss = loss + lambda_ponder * model.act.last_ponder

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item()

        if epoch % 10 == 0:
            print(
                f"Seed {seed} | Epoch {epoch:3d} | "
                f"Loss: {total / len(train_dl):.6f}"
            )

    model.eval()

    with torch.no_grad():
        train_pred = model(x_train).view(-1).cpu().numpy()
        test_pred = model(x_test).view(-1).cpu().numpy()

    return train_pred, test_pred
# >>> END NEW SEED-AWARE WRAPPER <<<

