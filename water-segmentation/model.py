import segmentation_models_pytorch as smp

def get_unet_model(config):
    model = smp.Unet(
        encoder_name=config['model']['encoder'],
        encoder_weights=config['model']['encoder_weights'],
        in_channels=3,
        classes=config['model']['num_classes'],
        activation=config['model']['activation']
    )
    return model