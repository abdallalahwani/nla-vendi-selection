"""Exploratory approximation to greedy order-one Vendi selection."""
from audit import p, select, load_food, np, time
from math import exp,pi,log

def bounds(h,M,P):
    r=exp(-h)
    c=2*pi*pi/h
    u=exp(-c)
    E=4*c*u/((1-u*u)*(1-u)**2)
    left=h*r**(M+1)*((log(2)+(M+1)*h)/(1-r)+h*r/(1-r)**2)
    right=h*r**(P+1)/(1-r)
    return E,left,right

