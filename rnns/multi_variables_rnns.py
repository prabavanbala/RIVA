import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class JointLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, pred_steps):
        super(JointLSTM, self).__init__()
        self.input_size = input_dim
        self.hid_size = hidden_dim
        self.num_layers = num_layers
        self.pred_steps = pred_steps

        self.embedding = nn.Linear(self.input_size, self.hid_size, True)
        self.lstm = nn.LSTM(input_size=self.hid_size, hidden_size=self.hid_size * 2, num_layers=self.num_layers,
                            bias=True,
                            batch_first=True)
        self.linear_1 = nn.Linear(self.hid_size * 2, self.hid_size * 2, bias=True)
        self.linear_2 = nn.Linear(self.hid_size * 2, self.input_size, bias=True)

    def multi_step_forward(self, src, pred_steps):
        output = []
        for i in range(pred_steps):
            x = self.embedding(src)
            x, (_, _) = self.lstm(x)
            x = self.linear_1(x)
            x = self.linear_2(x)
            out = x[:, -1, :]
            out = out.unsqueeze(1)
            if i == 0:
                output = out
            else:
                output = torch.cat([output, out], dim=1)

            src = torch.cat([src, out], dim=1)
            src = src[:, 1:, :]
        return output

    def single_step_forward(self, src):
        src = self.embedding(src)
        x, (_, _) = self.lstm(src)
        x = self.linear_1(x)
        x = self.linear_2(x)
        x = x[:, -1, :]
        return x

    def forward(self, src):
        output = self.multi_step_forward(src, self.pred_steps)
        return output


class JointTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads, num_layers, pred_steps):
        super(JointTransformer, self).__init__()

        self.input_size = input_dim
        self.hid_size = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.pred_steps = pred_steps

        self.embedding = nn.Linear(self.input_size, self.hid_size, True)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=self.hid_size, nhead=self.num_heads,
                                       dim_feedforward=self.hid_size),
            num_layers)

        self.linear = nn.Linear(self.hid_size, self.input_size, bias=True)

    def multi_step_forward(self, src, pred_steps):
        output = []
        for i in range(pred_steps):
            x = self.embedding(src)
            x = self.transformer(x)
            x = self.linear(x)
            out = x[:, -1, :]
            out = out.unsqueeze(1)
            if i == 0:
                output = out
            else:
                output = torch.cat([output, out], dim=1)

            src = torch.cat([src, out], dim=1)
            src = src[:, 1:, :]
        return output

    def single_step_forward(self, src):
        src = self.embedding(src)
        x = self.transformer(src)
        x = self.linear(x)
        out = x[:, -1, :]
        out = out.unsqueeze(1)
        return out
    def forward(self, src):
        output = self.multi_step_forward(src, self.pred_steps)
        return output


# ======================================================================= #


def multi_step_prediction(model, initial_input, num_steps):
    model.eval()  # Set the model to evaluation mode
    predicted_values = np.array([])
    current_input = initial_input.clone()
    with torch.no_grad():
        for _ in range(num_steps):
            # Predict the next step
            output = model(current_input)
            print(output.shape)
            if _ == 0:
                predicted_values = output
            predicted_values = torch.cat([predicted_values, output])
            new_input = output.unsqueeze(0)
            current_input = torch.cat([current_input[:, 1:, :], new_input], dim=1)
    return np.array(predicted_values)


def generate_data(num_samples, seq_length, input_dim, output_dim):
    X = np.random.randn(num_samples, seq_length, input_dim).astype(np.float32)
    y = np.random.randn(num_samples, 1, output_dim).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(y)


if __name__ == '__main__':
    pass