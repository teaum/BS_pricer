import numpy as np
from scipy.stats import norm
import yfinance as yf
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.interpolate import griddata




def compute_d1_d2(S, K, sigma, r, T, q):
    """Fonction utilitaire pour éviter de répéter le calcul de d1 et d2."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def calculate_call_price(S, K, sigma, r, T, q):
    d1, d2 = compute_d1_d2(S, K, sigma, r, T, q)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def calculate_put_price(S, K, sigma, r, T, q):
    d1, d2 = compute_d1_d2(S, K, sigma, r, T, q)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

def compute_delta(option_type, S, K, sigma, r, T, q):
    d1, _ = compute_d1_d2(S, K, sigma, r, T, q)
    if option_type.lower() == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    elif option_type.lower() == "put":
        return -np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type doit être 'Call' ou 'Put'")

def compute_gamma(S, K, sigma, r, T, q):
    d1, _ = compute_d1_d2(S, K, sigma, r, T, q)
    return (np.exp(-q * T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))

def compute_vega(S, K, sigma, r, T, q):
    d1, _ = compute_d1_d2(S, K, sigma, r, T, q)
    # Vega est souvent divisé par 100 pour représenter un changement de 1% de la volatilité
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) / 100 


def compute_implied_volatility(price, S, K, initial_guess, r, T, q, eps = 0.00001):
    max_iter = 500
    sigma_old = initial_guess
    for k in range (max_iter):
        theo_price = calculate_call_price(S, K, sigma_old, r, T, q)
        vega_percent = compute_vega(S, K, sigma_old, r, T, q)
        if vega_percent < 1e-8:
            return np.nan
        sigma_new = sigma_old - (theo_price - price)/(vega_percent*100)
        if sigma_new < 0 :
            return np.nan

        if (abs(sigma_old - sigma_new)<eps):
            break

        sigma_old = sigma_new
        

    implied_vol = sigma_new
    return implied_vol


def print_vol_surface(ticker_symbol):

    sous_jacent = yf.Ticker(ticker_symbol)
    spot_price = sous_jacent.history(period="1d")['Close'].iloc[-1]
    dates_expiration = sous_jacent.options


    today = datetime.now().date()
    maturity = []
    for date_str in dates_expiration:
        # 1. On transforme le texte en vraie date Python
        date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
        
        # 2. On calcule la différence en jours, puis en années
        T = (date_obj - today).days / 365.0
        maturity.append(T)


    r, q = 0.03, 0.04
    resultats = []
    for i in range (len(dates_expiration)):
        
        chaine = sous_jacent.option_chain(dates_expiration[i])
        calls_data = chaine.calls
        T_actuel = maturity[i]
        if T_actuel <= 0:
            continue
        for index, row in calls_data.iterrows():
            vrai_strike = row['strike']
            mid_price = (row['bid'] + row['ask'])/2
            if mid_price <= 0:
                continue
            
            vol_implicite_marche = compute_implied_volatility(mid_price, spot_price, vrai_strike, 0.4, r, T_actuel, q, eps=0.00001)
            resultats.append((T_actuel, vrai_strike, vol_implicite_marche))


    df_resultats = pd.DataFrame(resultats, columns=['Maturite', 'Strike', 'VolImplicite'])

    df_resultats.dropna(inplace=True)



    matu_range = np.linspace(0.2, 3, 400)
    strike_range = np.linspace(df_resultats["Strike"].min(), df_resultats["Strike"].max(), 400)

    T_range, K_range = np.meshgrid(matu_range,strike_range)



    final_matrix = griddata((df_resultats['Maturite'], df_resultats['Strike']), df_resultats['VolImplicite'], (T_range,K_range), method='linear')

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # L'instruction pour dessiner la surface (cmap permet de mettre de belles couleurs)
    surface = ax.plot_surface(T_range, K_range, final_matrix, cmap='viridis')

    plt.savefig('vol_surface.png', dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.show()

def main() :
    S = input("Quel sous-jacent voulez-vous étudier ?")
    K = float(input("Quel strike ?"))
    T = float(input("Quelle maturité ?"))
    r = float(input("Taux sans risque ?"))
    q = float(input("Taux de dividende ?"))
    option = input("Call ou Put Européen ?")

    sous_jacent = yf.Ticker(S)
    spot_price = sous_jacent.history(period="1d")['Close'].iloc[-1]

    dates_expiration = sous_jacent.options
    today = datetime.now().date()
    maturity = []
    for date_str in dates_expiration:
        # 1. On transforme le texte en vraie date Python
        date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
        
        # 2. On calcule la différence en jours, puis en années
        T_i = (date_obj - today).days / 365.0
        maturity.append(T_i)
    best_index = min(range(len(maturity)), key=lambda i: abs(maturity[i] - T))
    expi = dates_expiration[best_index]

    maturite = maturity[best_index]

    chaine_data = sous_jacent.option_chain(expi)
    if option == 'Call' :
        option_data = chaine_data.calls
    else :
        option_data = chaine_data.puts

    closest_strike = (option_data['strike'] - K).abs().idxmin()

    real_strike = option_data.loc[closest_strike]

    mid_price_market = (real_strike['bid'] + real_strike['ask'])/2

    vol_associee = compute_implied_volatility(mid_price_market, spot_price, real_strike['strike'],
                                                0.3, r, maturite, q, 0.00001)
    if option == 'Call' :
        price_final = calculate_call_price(spot_price, real_strike['strike'], vol_associee, r, maturite, q)
    else :
        price_final = calculate_put_price(spot_price, real_strike['strike'], vol_associee, r, maturite, q)

    delta = compute_delta(option, spot_price, real_strike['strike'], vol_associee, r, maturite, q)
    vega = compute_vega(spot_price, real_strike['strike'], vol_associee, r, maturite, q)
    gamma = compute_gamma(spot_price, real_strike['strike'], vol_associee, r, maturite, q)

    print(f"Prix BS : {price_final:.4f}")
    print(f"Delta : {delta:.4f}")
    print(f"Gamma : {gamma:.4f}")
    print(f"Vega : {vega:.4f}")

    choice = input("Voulez-vous afficher la surface de volatilité ?")

    if choice == 'Oui' :
        print_vol_surface(S)

    
main()



