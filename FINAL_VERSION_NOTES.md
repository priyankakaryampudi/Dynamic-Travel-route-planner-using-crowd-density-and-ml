# SmartRoute India — Final Test Notes

This version preserves the existing UI and adds two targeted fixes:

1. The six homepage destination images use valid Wikimedia Commons image URLs instead of broken placeholder URLs.
2. `app.py` automatically retrains the bundled demo crowd-density model if the serialized model was created with an incompatible scikit-learn version.

The automatic retraining uses `data/crowd_density.csv` and the scikit-learn version installed in the active environment.

## Photo sources
- Amber Fort: https://commons.wikimedia.org/wiki/File:Amber_fort,_Jaipur.jpg
- Gateway of India: https://commons.wikimedia.org/wiki/File:Gatewayofindia.jpg
- Golden Temple: https://commons.wikimedia.org/wiki/File:Golden_Temple_Photo.jpg
- Taj Mahal: https://commons.wikimedia.org/wiki/File:Taj-Mahal_CC0.jpg
- Goa Beach: https://commons.wikimedia.org/wiki/File:Goa_Beach.jpg
- Mysore Palace: https://commons.wikimedia.org/wiki/File:Mysore-Palace.jpg
