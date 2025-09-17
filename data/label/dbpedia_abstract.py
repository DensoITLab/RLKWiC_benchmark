import json
import requests
import xml.etree.ElementTree as ET
import pandas as pd
from SPARQLWrapper import SPARQLWrapper

def get_redirect_target(uri,sparql):
    sparql.setQuery("""
        SELECT ?target WHERE {
            <%(uri)s> <http://dbpedia.org/ontology/wikiPageRedirects> ?target .
        }
    """ % {'uri': uri})

    results = sparql.query().convert()
    bindings = results["results"]["bindings"]
    return bindings[0]["target"]["value"] if bindings else None


def get_abstract():
    sparql = SPARQLWrapper(endpoint='http://dbpedia.org/sparql', returnFormat='json')

    df = pd.read_csv('Recommendations.csv')
    entity = set(df['Recommended Entity'].values.tolist())

    entity_abst = {}


    for ent_orig in entity:
        ent = get_redirect_target(ent_orig,sparql)
        if ent is None:
            ent = ent_orig
        print(f"Entity: {ent}")
        sparql.setQuery(f"""
            PREFIX dbpedia-owl:  <http://dbpedia.org/ontology/>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

            SELECT ?o WHERE {{
                <{ent}> dbpedia-owl:abstract ?o .
            }}
        """)
        
        try:
            results = sparql.query().convert()
        except Exception as e:
            print("Error querying:", ent)
            print(e)

        entity_abst[ent_orig] = {'uri':ent, 'results':results}

        with open('entity_abstract.json',encoding='utf8',mode='wt') as fout:
            json.dump(entity_abst,fout,ensure_ascii=False)

def lookup_dbpedia_resource(keyword):
    endpoint = "https://lookup.dbpedia.org/api/search/KeywordSearch"
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (DBpediaLookupClient/1.0)"
    }
    params = {"QueryString": keyword}

    response = requests.get(endpoint, params=params, headers=headers)

    if response.status_code != 200:
        print(f"HTTP Error: {response.status_code}")
        print(response.text[:500])
        return []

    try:
        # Try JSON parsing
        data = response.json()
        return [(res["label"], res["uri"]) for res in data.get("results", [])]
    except requests.exceptions.JSONDecodeError:
        print("JSON parse failed. Trying XML...")
        return parse_dbpedia_lookup_xml(response.text)

def parse_dbpedia_lookup_xml(xml_text):
    uris = []
    try:
        root = ET.fromstring(xml_text)
        for result in root.findall(".//Result"):
            label = result.findtext("Label")
            uri = result.findtext("URI")
            uris.append((label, uri))
    except ET.ParseError as e:
        print("XML parse error:", e)
    return uris

def find_not_found():
    with open('entity_abstract.json',encoding='utf8',mode='rt') as f:
        entity_abst = json.load(f)
    for entity in entity_abst.keys():
        b = entity_abst[entity]['results']['results']['bindings']
        not_found = True
        for b in b:
            if b["o"]["xml:lang"] == 'en':
                not_found = False
                abst = b["o"]["value"]
        if not_found:
            print(f'not found {entity}')
            print(lookup_dbpedia_resource(entity.split('/')[-1]))

get_abstract()
#find_not_found()
