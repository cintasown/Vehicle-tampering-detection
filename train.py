from rfdetr import RFDETRBase

if __name__ == "__main__":
    model = RFDETRBase(gradient_checkpointing=True)
    model.train(
        dataset_dir="dataset",
        epochs=40,
        batch_size=1,
        grad_accum_steps=16,
        lr=1e-4,
        output_dir="output",
        num_workers=0,
    )