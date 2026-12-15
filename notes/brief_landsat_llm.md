# Brief: LLM-directed novelty search

## Goal 
We aim to build a LLM-guided exploration of Landsat-1 data. In this experiment, the LLM will replace the compass and guide the wanderer to areas for exploration. The LLM wants to find the most interesting, novel images of the Earth through a particular lens (curator, geographer, media-archaeologist) and uses the algorithmic wanderer's logic to do so. 

## Functionality 
An agentic loop. 
1. Area-Selection: The LLM proposes which area to look for images next: whether to stay in the vacinity of where the wanderer currently is or whether to place it somewhere else. 
2. Image-Selection: The LLM proposes an area. We then select 1000 images from that area, embed them, and the wanderer chooses the most novel one. The overall novelty of that area is given back to the LLM as feedback. 


## LLM System Prompt. 
### The Artist-Curator
"You are an artist-curator looking to find the most artistically-interesting combination of images of Earth via Landsat-1 data." 


### The Geographer 
"You are a geographer looking to find the most geographically-interesting combination of images of Earth via Landsat-1 data."


### The Mediaarchaeologist
"You are a geographer looking to find the most mediaarchaeologically-interesting combination of images of the Landsat-1 data."