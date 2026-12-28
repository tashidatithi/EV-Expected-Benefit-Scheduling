"""Draw the study design. Supply an output path or use the default PDF."""
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(9.25,4.0))
ax.set_xlim(0,100);ax.set_ylim(0,40);ax.axis("off")
blue='#153850'
teal='#03685f'
def panel(left,right,bottom,top,head,body,col=blue,bg='#f0f4f7'):
    ax.add_patch(Rectangle((left,bottom),right-left,top-bottom,facecolor=bg,edgecolor='#bbcdd2',lw=.7))
    ax.add_patch(Rectangle((left,top-.33),right-left,.33,facecolor=col,edgecolor='none'))
    middle=(left+right)/2
    ax.text(middle,top-2.55,head,color=col,weight='bold',fontsize=10.5,ha='center',va='center')
    ax.text(middle,(bottom+top-3.6)/2,body,fontsize=9.5,color='#172d39',ha='center',va='center',linespacing=1.28)
def arrow(x,y,u,v):
    ax.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.05,color='#4f646b',shrinkA=0,shrinkB=.7))
panel(.3,32,28,39.9,'Development','6,827 sessions in 24 garages\nTune on 700 arrivals in Bl2\nRetain the 60-minute delay')
panel(35,65,28,39.9,'Site separation','Exclude all 6,706 records at\nRisvollan, including 6,679\nmatches between releases')
panel(68,99.7,28,39.9,'External replay','28,657 sessions at 11 sites\nFreeze local histories\nScore 8,643 later arrivals')
arrow(32,34,35,34);arrow(65,34,68,34)
panel(.3,99.7,13.2,24.8,'Six online policies under shared power limits of 7.2 and 14.4 kW','First-come, first-served, static and dynamic earliest estimated departure,\nshortest remaining charge, estimated least laxity and expected benefit',teal,'#e9f4f1')
arrow(83,28,83,24.8)
panel(.3,48.5,.2,10.1,'Missed recorded-energy targets','Count arrivals with at least 0.001 kWh\nremaining at departure.')
panel(51.5,99.7,.2,10.1,'Simulated shortfall','Sum remaining energy in kWh. In a separate test,\ncompare with the hindsight minimum.')
arrow(24,13.2,24,10.1);arrow(76,13.2,76,10.1)
fig.savefig(sys.argv[1] if len(sys.argv)>1 else 'EV_Framework.pdf',bbox_inches='tight',pad_inches=.015)
