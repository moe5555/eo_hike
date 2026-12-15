# Brief: Embedding-based Navigation

As a contrast to the cartesian, latitude and longitude compass, we explore an embedding compass. We train an embedding on Landsat-1 data and allow the walker to navigate through the dataset via its embedding. The offers presented to the walker are based on proximity and distance within the embedding, not based on the proximity/distance on Earth. 

## Data
The embedding will be self-trained on Landsat-1 tiles. 

## Clock 
A clock offer that shows the closest tile in the embedding space to the current tile of the same aquisition pass or time. 